# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from dataclasses import dataclass
import inspect
from typing import Mapping

import torch

from src.utils import activation_utils
from src.utils import octree_utils

'''
Adaptive sparse voxel pruning and subdivision.
There are three types of data mode to tackle.

1. Per-voxel attribute:
   Each voxel has it's own non-trainable data field.

2. Per-voxel parameters:
   Similar to per-voxel attribute but these are trainable parameters.

3. Grid points parameters:
   The trainable parameters are attached to the eight grid points of each voxel.
   A grid point parameter can be shared by adjacent voxels.
'''

@dataclass(frozen=True)
class LayoutChangeInfo:
    """Identity and row mappings produced by an adaptive layout mutation.

    ``new_to_old_voxel`` maps every new voxel to the old row from which its
    persistent evidence should be initialized.  For retained voxels this is an
    exact identity match; for new children it is the subdivided parent row.
    ``exact_new_to_old_voxel`` is ``-1`` for those newly-created children.

    The old tensors are references to the pre-mutation layout, not clones.  A
    listener that needs to retain them beyond its synchronous callback should
    explicitly clone or move them to CPU.
    """

    operation: str
    version: int
    old_signature: object
    new_signature: object
    old_octpath: torch.Tensor
    old_octlevel: torch.Tensor
    new_octpath: torch.Tensor
    new_octlevel: torch.Tensor
    old_grid_pts_key: torch.Tensor
    new_grid_pts_key: torch.Tensor
    kept_old_indices: torch.Tensor
    subdivided_old_indices: torch.Tensor
    old_to_new_voxel: torch.Tensor
    new_to_old_voxel: torch.Tensor
    exact_new_to_old_voxel: torch.Tensor
    new_voxel_is_child: torch.Tensor
    optimizer_renewed: bool

    @property
    def old_voxel_count(self):
        return len(self.old_octpath)

    @property
    def new_voxel_count(self):
        return len(self.new_octpath)

    @property
    def new_parent_old_index(self):
        """Old parent rows for children and ``-1`` for retained voxels."""
        parent = torch.full_like(self.new_to_old_voxel, -1)
        parent[self.new_voxel_is_child] = self.new_to_old_voxel[self.new_voxel_is_child]
        return parent

    @property
    def old_voxel_identity(self):
        return torch.cat(
            [self.old_octpath.long().reshape(-1, 1), self.old_octlevel.long().reshape(-1, 1)],
            dim=1,
        )

    @property
    def new_voxel_identity(self):
        return torch.cat(
            [self.new_octpath.long().reshape(-1, 1), self.new_octlevel.long().reshape(-1, 1)],
            dim=1,
        )

    def transfer_voxel_tensor(self, tensor, inherit_children=True, fill_value=0):
        """Transfer an old per-voxel tensor into the new row layout.

        With the default ``inherit_children=True``, subdivision children copy
        their parent's row.  Setting it to false copies exact survivors only
        and initializes new children with ``fill_value``.
        """
        if tensor.ndim == 0 or tensor.shape[0] != self.old_voxel_count:
            raise ValueError(
                "a transferred tensor must have one leading row per old voxel "
                f"({self.old_voxel_count})"
            )
        if inherit_children:
            source = self.new_to_old_voxel.to(tensor.device)
            return tensor.index_select(0, source)

        shape = (self.new_voxel_count, *tensor.shape[1:])
        transferred = torch.full(shape, fill_value, dtype=tensor.dtype, device=tensor.device)
        exact = self.exact_new_to_old_voxel.to(tensor.device)
        has_source = exact >= 0
        transferred[has_source] = tensor.index_select(0, exact[has_source])
        return transferred

    def transfer_evidence(self, evidence, inherit_children=True, fill_value=0):
        """Transfer a mapping of named per-voxel evidence tensors."""
        if not isinstance(evidence, Mapping):
            raise TypeError("evidence must be a mapping of names to tensors")
        return {
            name: self.transfer_voxel_tensor(
                value,
                inherit_children=inherit_children,
                fill_value=fill_value,
            )
            for name, value in evidence.items()
        }

    def transfer_evidence_buffer(self, buffer):
        """Remap a duck-typed ``EvidenceBuffer`` without importing the prior.

        Exact octree identities are preserved and subdivision children inherit
        their old parent's EMA values.  The optional ``recently_subdivided``
        field is marked for new children.
        """
        required = ('keys', 'values', 'valid', 'fields', 'initialize')
        if not all(hasattr(buffer, name) for name in required):
            raise TypeError("buffer does not implement the EvidenceBuffer interface")
        if buffer.keys is None:
            destination = self.new_octpath.device
        else:
            destination = buffer.keys.device
            old_identity = self.old_voxel_identity.to(destination)
            if buffer.keys.shape != old_identity.shape or not torch.equal(
                    buffer.keys.to(destination), old_identity):
                raise ValueError("evidence buffer does not match the pre-change voxel layout")

        old_values = dict(buffer.values)
        old_valid = dict(buffer.valid)
        new_identity = self.new_voxel_identity.to(destination)
        buffer.initialize(
            new_identity,
            signature=self.new_signature,
            device=destination,
        )
        for name in buffer.fields:
            if name in old_values:
                if hasattr(buffer, '_ensure_field'):
                    buffer._ensure_field(name)
                buffer.values[name].copy_(
                    self.transfer_voxel_tensor(old_values[name]).to(destination))
            if name in old_valid:
                if hasattr(buffer, '_ensure_field'):
                    buffer._ensure_field(name)
                buffer.valid[name].copy_(
                    self.transfer_voxel_tensor(old_valid[name]).to(destination))
        if 'recently_subdivided' in buffer.fields:
            if hasattr(buffer, '_ensure_field'):
                buffer._ensure_field('recently_subdivided')
            child = self.new_voxel_is_child.to(destination)
            buffer.values['recently_subdivided'][child] = 1.0
            buffer.valid['recently_subdivided'][child] = True
        return int((self.exact_new_to_old_voxel >= 0).sum().item())

    def grid_index_mappings(self):
        """Return exact ``(new_to_old, old_to_new)`` shared-grid mappings.

        Grid-point mappings are computed lazily because materializing them can
        be expensive for large scenes.  Newly introduced or removed grid rows
        receive ``-1``.
        """
        old_keys = self.old_grid_pts_key
        new_keys = self.new_grid_pts_key.to(old_keys.device)
        if old_keys.ndim == 1:
            old_keys = old_keys.unsqueeze(-1)
        if new_keys.ndim == 1:
            new_keys = new_keys.unsqueeze(-1)
        if old_keys.shape[1:] != new_keys.shape[1:]:
            raise ValueError("old and new grid keys must have the same row shape")

        combined = torch.cat([old_keys, new_keys], dim=0)
        if combined.numel() == 0:
            return (
                torch.empty(len(new_keys), dtype=torch.long, device=old_keys.device),
                torch.empty(len(old_keys), dtype=torch.long, device=old_keys.device),
            )
        _, inverse = torch.unique(combined, dim=0, return_inverse=True)
        old_inverse = inverse[:len(old_keys)]
        new_inverse = inverse[len(old_keys):]
        lookup_size = int(inverse.max().item()) + 1

        old_lookup = torch.full(
            (lookup_size,), -1, dtype=torch.long, device=old_keys.device)
        old_lookup[old_inverse] = torch.arange(len(old_keys), device=old_keys.device)
        new_to_old = old_lookup[new_inverse]

        new_lookup = torch.full_like(old_lookup, -1)
        new_lookup[new_inverse] = torch.arange(len(new_keys), device=old_keys.device)
        old_to_new = new_lookup[old_inverse]
        return new_to_old, old_to_new


class SVAdaptive:

    @property
    def layout_version(self):
        """Monotonic count of completed pruning/subdivision operations."""
        return getattr(self, '_layout_version', 0)

    @property
    def layout_change_in_progress(self):
        return getattr(self, '_layout_change_in_progress', False)

    def register_layout_change_callback(self, callback):
        """Register a synchronous layout listener.

        A function may accept ``(model, change)`` or just ``(change)``.  An
        adapter object with an ``on_layout_change`` method is accepted too.  A
        prior ``EvidenceBuffer`` can be registered directly and is remapped by
        identity/parentage.  Registering the same listener twice is a no-op.
        """
        target = getattr(callback, 'on_layout_change', callback)
        if not callable(target):
            raise TypeError("layout callback must be callable or define on_layout_change")
        callbacks = getattr(self, '_layout_change_callbacks', None)
        if callbacks is None:
            callbacks = []
            self._layout_change_callbacks = callbacks
        if not any(existing is callback for existing in callbacks):
            callbacks.append(callback)
        return callback

    def unregister_layout_change_callback(self, callback):
        callbacks = getattr(self, '_layout_change_callbacks', None)
        if callbacks is None:
            return False
        for index, existing in enumerate(callbacks):
            if existing is callback:
                callbacks.pop(index)
                return True
        return False

    def invalidate_layout_caches(self):
        """Drop model-side tensors derived from the sparse layout."""
        for name in (
            '_vox_size_inv',
            '_vox_size_inv_signature',
            '_grid_pts_xyz',
            '_grid_pts_xyz_signature',
        ):
            if hasattr(self, name):
                delattr(self, name)

    def _invoke_layout_change_callback(self, callback, change):
        if all(hasattr(callback, name) for name in ('keys', 'values', 'valid', 'initialize')):
            change.transfer_evidence_buffer(callback)
            return
        target = getattr(callback, 'on_layout_change', callback)
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            target(self, change)
            return
        try:
            signature.bind(self, change)
        except TypeError:
            try:
                signature.bind(change)
            except TypeError as error:
                raise TypeError(
                    "layout callback must accept (model, change) or (change)"
                ) from error
            target(change)
        else:
            target(self, change)

    def _notify_layout_change(self, change):
        self._layout_version = change.version
        self.invalidate_layout_caches()
        for callback in tuple(getattr(self, '_layout_change_callbacks', ())):
            self._invoke_layout_change_callback(callback, change)

    # Public alias for integrations that perform an out-of-tree layout edit.
    notify_layout_change = _notify_layout_change

    @torch.no_grad()
    def pruning(self, prune_mask, renew_states=True):
        '''
        Prune sparse voxels.
        The grid points and the optimizer are updated accordingly.
        Input:
            @prune_mask      [N] Mask indicating the voxels to prune.
            @renew_states    Set to false if you want to renew optimizer in other place.
        '''
        if prune_mask.ndim == 2 and prune_mask.shape[1] == 1:
            prune_mask = prune_mask.squeeze(1)
        if prune_mask.ndim != 1 or prune_mask.numel() != self.num_voxels:
            raise ValueError("prune_mask must contain one value per voxel")
        prune_mask = prune_mask.to(dtype=torch.bool)
        kept_idx = (~prune_mask).argwhere().squeeze(1)

        old_signature = getattr(self, 'signature', None)
        old_octpath = self.octpath.detach()
        old_octlevel = self.octlevel.detach()
        old_grid_pts_key = self.grid_pts_key.detach()
        old_voxel_count = self.num_voxels

        self._layout_change_in_progress = True
        try:
            self.clear_optimizer_states()
            self._prune_attr(kept_idx)
            self._prune_voxel_parameters(kept_idx)
            self._prune_grid_pts_parameters(kept_idx)
            if renew_states:
                self.renew_optimizer_states()
        finally:
            self._layout_change_in_progress = False

        old_to_new = torch.full(
            (old_voxel_count,), -1, dtype=torch.long, device=kept_idx.device)
        old_to_new[kept_idx] = torch.arange(len(kept_idx), device=kept_idx.device)
        empty = torch.empty(0, dtype=torch.long, device=kept_idx.device)
        change = LayoutChangeInfo(
            operation='prune',
            version=self.layout_version + 1,
            old_signature=old_signature,
            new_signature=getattr(self, 'signature', None),
            old_octpath=old_octpath,
            old_octlevel=old_octlevel,
            new_octpath=self.octpath.detach(),
            new_octlevel=self.octlevel.detach(),
            old_grid_pts_key=old_grid_pts_key,
            new_grid_pts_key=self.grid_pts_key.detach(),
            kept_old_indices=kept_idx,
            subdivided_old_indices=empty,
            old_to_new_voxel=old_to_new,
            new_to_old_voxel=kept_idx,
            exact_new_to_old_voxel=kept_idx,
            new_voxel_is_child=torch.zeros(
                len(kept_idx), dtype=torch.bool, device=kept_idx.device),
            optimizer_renewed=bool(renew_states),
        )
        self._notify_layout_change(change)
        return change

    @torch.no_grad()
    def subdividing(self, subdivide_mask, save_gpu=False, renew_states=True):
        '''
        Prune sparse voxels.
        The grid points and the optimizer are updated accordingly.
        Input:
            @subdivide_mask  [N] Mask indicating the voxels to subdivide.
            @save_gpu        Set to true if you want to save some GPU memory.
            @renew_states    Set to false if you want to renew optimizer in other place.
        '''
        # Compute voxel index to keep and to subdivide.
        if subdivide_mask.ndim == 2 and subdivide_mask.shape[1] == 1:
            subdivide_mask = subdivide_mask.squeeze(1)
        if subdivide_mask.ndim != 1 or subdivide_mask.numel() != self.num_voxels:
            raise ValueError("subdivide_mask must contain one value per voxel")
        subdivide_mask = subdivide_mask.to(dtype=torch.bool)
        kept_idx = (~subdivide_mask).argwhere().squeeze(1)
        subdivide_idx = subdivide_mask.argwhere().squeeze(1)

        # Subdivided the selected voxels into their eight octants
        old_signature = getattr(self, 'signature', None)
        old_octpath = self.octpath.detach()
        old_octlevel = self.octlevel.detach()
        old_grid_pts_key = self.grid_pts_key.detach()
        old_voxel_count = self.num_voxels

        self._layout_change_in_progress = True
        try:
            self.clear_optimizer_states()
            self._subdivide_attr(kept_idx, subdivide_idx)
            self._subdivide_voxel_parameters(kept_idx, subdivide_idx)
            self._subdivide_grid_pts_parameters(kept_idx, subdivide_idx, save_gpu=save_gpu)
            if renew_states:
                self.renew_optimizer_states()
        finally:
            self._layout_change_in_progress = False

        old_to_new = torch.full(
            (old_voxel_count,), -1, dtype=torch.long, device=kept_idx.device)
        old_to_new[kept_idx] = torch.arange(len(kept_idx), device=kept_idx.device)
        inherited_parent = subdivide_idx.repeat_interleave(8)
        new_to_old = torch.cat([kept_idx, inherited_parent])
        exact_new_to_old = torch.cat([
            kept_idx,
            torch.full_like(inherited_parent, -1),
        ])
        new_is_child = torch.cat([
            torch.zeros(len(kept_idx), dtype=torch.bool, device=kept_idx.device),
            torch.ones(len(inherited_parent), dtype=torch.bool, device=kept_idx.device),
        ])
        change = LayoutChangeInfo(
            operation='subdivide',
            version=self.layout_version + 1,
            old_signature=old_signature,
            new_signature=getattr(self, 'signature', None),
            old_octpath=old_octpath,
            old_octlevel=old_octlevel,
            new_octpath=self.octpath.detach(),
            new_octlevel=self.octlevel.detach(),
            old_grid_pts_key=old_grid_pts_key,
            new_grid_pts_key=self.grid_pts_key.detach(),
            kept_old_indices=kept_idx,
            subdivided_old_indices=subdivide_idx,
            old_to_new_voxel=old_to_new,
            new_to_old_voxel=new_to_old,
            exact_new_to_old_voxel=exact_new_to_old,
            new_voxel_is_child=new_is_child,
            optimizer_renewed=bool(renew_states),
        )
        self._notify_layout_change(change)
        return change

    @torch.no_grad()
    def sh_degree_add1(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    @torch.no_grad()
    def compute_training_stat(self, camera_lst):
        '''
        Compute the following statistic of each voxel from the given cameras.
        1. max_w:             the maximum blending weight.
        2. min_samp_interval: the minimum sampling interval (inverse of maximum sampling rate).
        3. view_cnt:          number of cameras with non-zero blending weight.

        Input:
            @camera_lst    [Camera, ...] A list of cameras.
        '''
        self.freeze_vox_geo()
        max_w = torch.zeros([self.num_voxels, 1], dtype=torch.float32, device="cuda")
        min_samp_interval = torch.full([self.num_voxels, 1], 1e30, dtype=torch.float32, device="cuda")
        view_cnt = torch.zeros([self.num_voxels, 1], dtype=torch.float32, device="cuda")
        for camera in camera_lst:
            max_w_i = self.render(camera, color_mode='dontcare', track_max_w=True)['max_w']
            max_w = torch.maximum(max_w, max_w_i)

            vis_idx = (max_w_i > 0).squeeze().argwhere().squeeze()
            zdist = ((self.vox_center[vis_idx] - camera.position) * camera.lookat).sum(-1, keepdims=True)
            samp_interval = zdist * camera.pix_size
            min_samp_interval[vis_idx] = torch.minimum(min_samp_interval[vis_idx], samp_interval)

            view_cnt[vis_idx] += 1

        stat_pkg = {
            'max_w': max_w,
            'min_samp_interval': min_samp_interval,
            'view_cnt': view_cnt,
        }
        self.unfreeze_vox_geo()
        return stat_pkg

    @torch.no_grad()
    def clear_optimizer_states(self):
        if not hasattr(self, 'optimizer'):
            return
        for name in self.per_voxel_param_lst + self.grid_pts_param_lst:
            param = getattr(self, name)
            if self.optimizer.state.__contains__(param):
                del self.optimizer.state[param]
            else:
                print(f"Optimizer doesn't has state of \"{name}\".")
            torch.cuda.empty_cache()

    @torch.no_grad()
    def renew_optimizer_states(self):
        if not hasattr(self, 'optimizer'):
            return
        lookup = {
            group['name']: idx
            for idx, group in enumerate(self.optimizer.param_groups)
        }
        for name in self.per_voxel_param_lst + self.grid_pts_param_lst:
            # WARNING: may cause error if a param is never optimized.
            group_idx = lookup[name]
            new_param = getattr(self, name)
            assert len(self.optimizer.param_groups[group_idx]['params']) == 1
            self.optimizer.param_groups[group_idx]['params'][0] = new_param
            self.optimizer.state[new_param] = {}
            torch.cuda.empty_cache()

    #################################################
    # The following are the low-level functions for
    # sparse voxels pruning and subdivision.
    #################################################
    @torch.no_grad()
    def _prune_attr(self, kept_idx):
        '''
        Prune non-trainable per-voxel attributes.
        Input:
            @kept_idx: the voxels to be kept.
        '''
        for name in self.per_voxel_attr_lst:
            ori_attr = getattr(self, name)
            new_attr = mask_cat_perm(ori_attr, kept_idx=kept_idx)
            setattr(self, name, new_attr)
            del ori_attr
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _subdivide_attr(self, kept_idx, subdivide_idx):
        '''
        Subdivide non-trainable per-voxel attributes.
        Input:
            @kept_idx: the voxels to be kept.
            @subdivide_idx: the voxels to be subdivided.
        '''
        octpath, octlevel = octree_utils.gen_children(
            self.octpath[subdivide_idx],
            self.octlevel[subdivide_idx])
        vox_center, vox_size = octree_utils.octpath_decoding(
            octpath,
            octlevel,
            self.scene_center,
            self.scene_extent)

        special_subdiv = dict(
            octpath=octpath,
            octlevel=octlevel,
            vox_center=vox_center,
            vox_size=vox_size,
        )

        for name in self.per_voxel_attr_lst:
            ori_attr = getattr(self, name)
            if name in special_subdiv:
                subdiv_attr = special_subdiv.pop(name)
            else:
                subdiv_attr = ori_attr[subdivide_idx].repeat_interleave(8, dim=0)
            new_attr = mask_cat_perm(
                ori_attr,
                kept_idx=kept_idx,
                cat_tensor=subdiv_attr)
            setattr(self, name, new_attr)
            del ori_attr, subdiv_attr
            torch.cuda.empty_cache()

        assert len(special_subdiv) == 0

    @torch.no_grad()
    def _prune_voxel_parameters(self, kept_idx):
        '''
        Prune trainable per-voxel parameters.
        Input:
            @kept_idx: the voxels to be kept.
        '''

        # Update voxel trainable parameters
        for name in self.per_voxel_param_lst:
            ori_param = getattr(self, name).detach()
            torch.cuda.empty_cache()

            # Update parameter
            new_param = mask_cat_perm(
                ori_param,
                kept_idx=kept_idx).requires_grad_()
            setattr(self, name, new_param)
            del ori_param, new_param
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _subdivide_voxel_parameters(self, kept_idx, subdivide_idx):
        '''
        Subdivide trainable per-voxel parameters.
        Input:
            @kept_idx: the voxels to be kept.
            @subdivide_idx: the voxels to be subdivided.
        '''

        # Update voxel trainable parameters
        for name in self.per_voxel_param_lst:
            ori_param = getattr(self, name).detach()
            torch.cuda.empty_cache()

            # Update parameter
            subdiv_param = ori_param[subdivide_idx].repeat_interleave(8, dim=0)
            new_param = mask_cat_perm(
                ori_param,
                kept_idx=kept_idx,
                cat_tensor=subdiv_param).requires_grad_()
            setattr(self, name, new_param)
            del ori_param, subdiv_param, new_param
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _prune_grid_pts_parameters(self, kept_idx):
        '''
        Prune trainable grid_pts parameters.
        NOTE: This function assume per-voxel attributes are already updated.
        Input:
            @kept_idx: the voxels to be kept.
        '''

        # Assume per-voxel attributes are already updated.
        # Re-build the link between voxel and grid_pts.
        old_vox_key = self.vox_key.clone()
        new_grid_pts_key, new_vox_key = octree_utils.build_grid_pts_link(self.octpath, self.octlevel)
        new_num_grid_pts = len(new_grid_pts_key)
        self.grid_pts_key, self.vox_key = new_grid_pts_key, new_vox_key

        # Update grid_pts parameters from voxel
        for name in self.grid_pts_param_lst:
            ori_grid_pts = getattr(self, name).detach()
            torch.cuda.empty_cache()

            # Update parameter
            ori_vox_grid_pts_val = ori_grid_pts[old_vox_key]
            new_vox_val = mask_cat_perm(
                ori_vox_grid_pts_val,
                kept_idx=kept_idx)
            new_param = agg_voxel_into_grid_pts(
                new_num_grid_pts,
                new_vox_key,
                new_vox_val).requires_grad_()
            setattr(self, name, new_param)
            del ori_grid_pts, ori_vox_grid_pts_val, new_vox_val, new_param
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _subdivide_grid_pts_parameters(self, kept_idx, subdivide_idx, save_gpu=False, reset_optim=False):
        '''
        Subdivide trainable grid_pts parameters.
        NOTE: This function assume per-voxel attributes are already updated.
        Input:
            @kept_idx: the voxels to be kept.
            @subdivide_idx: the voxels to be subdivided.
        '''

        # Assume per-voxel attributes are already updated.
        # Re-build the link between voxel and grid_pts.
        old_vox_key = self.vox_key.clone()
        new_grid_pts_key, new_vox_key = octree_utils.build_grid_pts_link(self.octpath, self.octlevel)
        new_num_grid_pts = len(new_grid_pts_key)
        self.grid_pts_key, self.vox_key = new_grid_pts_key, new_vox_key

        if save_gpu:
            kept_idx = kept_idx.cpu()
            subdivide_idx = subdivide_idx.cpu()
            old_vox_key = old_vox_key.cpu()

        # Update grid points parameters from voxel
        for name in self.grid_pts_param_lst:
            ori_grid_pts = getattr(self, name).detach()
            if save_gpu:
                ori_grid_pts = ori_grid_pts.cpu()
            torch.cuda.empty_cache()

            # Update parameter
            # First we gather grid_pts values into each voxel first.
            # The voxel is then subdivided by trilinear interpolation.
            # Finally, we gather voxel values back to the grid_pts.
            ori_vox_grid_pts_val = ori_grid_pts[old_vox_key]
            subdiv_vox_grid_pts_val = subdivide_by_interp(
                ori_vox_grid_pts_val[subdivide_idx])
            new_vox_val = mask_cat_perm(
                ori_vox_grid_pts_val,
                kept_idx=kept_idx,
                cat_tensor=subdiv_vox_grid_pts_val)
            del ori_grid_pts, ori_vox_grid_pts_val, subdiv_vox_grid_pts_val
            torch.cuda.empty_cache()

            new_param = agg_voxel_into_grid_pts(
                new_num_grid_pts,
                new_vox_key,
                new_vox_val).cuda().requires_grad_()
            setattr(self, name, new_param)
            del new_vox_val, new_param
            torch.cuda.empty_cache()


# Some helpful functions
def mask_cat_perm(tensor, kept_idx=None, cat_tensor=None, perm=None):
    '''
    Perform tensor masking, concatenation, and permutation.
    '''
    if kept_idx is None and cat_tensor is None and perm is None:
        raise Exception("No op for mask_cat_perm??")
    device = tensor.device
    if kept_idx is not None:
        tensor = tensor[kept_idx.to(device)]
    if cat_tensor is not None:
        tensor = torch.cat([tensor, cat_tensor.to(device)])
    if perm is not None:
        assert len(perm) == len(tensor)
        tensor = tensor[perm.to(device)]
    return tensor.contiguous()

def agg_voxel_into_grid_pts(num_grid_pts, vox_key, vox_val, reduce='mean'):
    '''
    Aggregate per-voxel data into their eight grid points.
    Input:
        @num_grid_pts  Number of final grid points.
        @vox_key       [N, 8] Index to the eight grid points of each voxel.
        @vox_val       [N, 8, *] Data of the eight grid points of each voxel.
    Output:
        @new_param     [num_grid_pts, *] Grid points data aggregated from vox_val.
    '''
    ch = vox_val.shape[2:]
    device = vox_val.device
    vox_key = vox_key.to(device)
    new_param = torch.zeros([num_grid_pts, *ch], dtype=torch.float32, device=device)
    new_param.index_reduce_(
        dim=0,
        index=vox_key.flatten(),
        source=vox_val.flatten(0,1),
        reduce=reduce,
        include_self=False)
    # Equivalent implementation by old API
    # new_param /= vox_key.flatten().bincount(minlength=num_grid_pts).unsqueeze(-1)
    # new_param.nan_to_num_()
    return new_param.contiguous()

def subdivide_by_interp(vox_val):
    '''
    Subdivide grid point data by trilinear interpolation.
    The subdivided children order is the same as those from `_subdivide_attr` and `gen_children`.
    Input:
        @vox_val       [N, 8, *] Data of the eight grid points of each voxel.
    Output:
        @new_vox_val   [8N, 8, *] Data of the eight grid points of the subdivided voxel.
    '''
    vox_val = vox_val.contiguous()
    main_idx = torch.arange(8, dtype=torch.int64, device=vox_val.device)
    new_vox_val = torch.zeros([len(vox_val), 8, *vox_val.shape[1:]], device=vox_val.device)
    new_vox_val[:, main_idx, main_idx] = vox_val
    new_vox_val[:, main_idx, main_idx^0b001] = 0.5 * (vox_val + vox_val[:, main_idx^0b001])
    new_vox_val[:, main_idx, main_idx^0b010] = 0.5 * (vox_val + vox_val[:, main_idx^0b010])
    new_vox_val[:, main_idx, main_idx^0b100] = 0.5 * (vox_val + vox_val[:, main_idx^0b100])
    new_vox_val[:, main_idx, main_idx^0b011] = 0.25 * (
        vox_val + \
        vox_val[:, main_idx^0b001] + \
        vox_val[:, main_idx^0b010] + \
        vox_val[:, main_idx^0b011]
    )
    new_vox_val[:, main_idx, main_idx^0b101] = 0.25 * (
        vox_val + \
        vox_val[:, main_idx^0b001] + \
        vox_val[:, main_idx^0b100] + \
        vox_val[:, main_idx^0b101]
    )
    new_vox_val[:, main_idx, main_idx^0b110] = 0.25 * (
        vox_val + \
        vox_val[:, main_idx^0b010] + \
        vox_val[:, main_idx^0b100] + \
        vox_val[:, main_idx^0b110]
    )
    new_vox_val[:, main_idx, main_idx^0b111] = vox_val.mean(1, keepdim=True)

    new_vox_val = new_vox_val.reshape(len(vox_val)*8, *vox_val.shape[1:])
    return new_vox_val.contiguous()
