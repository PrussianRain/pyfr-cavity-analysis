# -*- coding: utf-8 -*-
"""
[soln-plugin-wallsource]
Export wall-surface source data for an external (self-written) retarded-time
Ffowcs Williams-Hawkings solver.

This plugin performs NO FWH integration. It only writes out what an FWH solver
needs:
  - surface quadrature data: point locations x_src, areas dA, outward normals n
    (static, written once when the dataset is created)
  - wall pressure time series p(x_src, t) at those points
    (optionally dp/dt and the full primitive set)

The surface discretisation is taken from PyFR itself (mesh.bcon +
SurfaceIntegrator), giving the same quadrature points / normals / areas the
solver uses for its own face fluxes. This lets you separate "formulation
differences" (the built-in one evaluates all sources at a common emission
time; yours uses true retarded time) from "discretisation differences".

Note on surface selection: for a boundary name this plugin uses
mesh.bcon[name] directly, i.e. the faces that lie ON that boundary. The
alternative -- parse_region_expr(name).surface_faces(mesh) -- returns the
surface of the whole element layer adjacent to the boundary, which is a
closed shell of about twice the wall area with sum dA.n = 0. That is what a
permeable control surface should be (and is what the built-in fwh integrates
over), but it is not the solid wall.

--------------------------------------------------------------------------
INSTALLATION (release distribution, add files manually)
--------------------------------------------------------------------------
1) Copy this file into the PyFR plugins directory, e.g.
       <site-packages>/pyfr/plugins/wallsource.py
2) Add one line to the __init__.py in the same directory, next to the other
   soln plugin imports:
       from pyfr.plugins.wallsource import WallSourcePlugin

--------------------------------------------------------------------------
CONFIGURATION
--------------------------------------------------------------------------
[soln-plugin-wallsource]
surface      = {cavitywall, shearfront, shearback, shearside}
                             ; one or more boundary names, comma separated,
                             ; braces optional; bc/xxx form also accepted.
                             ; A geometric expression containing '(' is taken
                             ; as a single surface.
quad-deg     = 6             ; face quadrature degree (see the note below)
point-stride = 1             ; merge every N face quadrature points into one
file         = wall-p.h5
file-dataset = wall
nsteps       = 1000          ; sampling cadence: give either nsteps or dt
# dt         = 1.0e-5
tstart       = 0.0
precision    = single        ; single | double  (output storage only; the
                             ; solution and all arithmetic stay double)
p-ref        = p_inf         ; stored quantity is (p - p-ref); accepts a number
                             ; or an expression over [constants]. 0 = absolute p
no-slip      = true          ; solid wall: set u=0 and apply the total-enthalpy
                             ; correction to p
write-dpdt   = false         ; also write dp/dt (costs one extra RHS per sample)
fields       = p             ; p | all (all = rho,u,v,w,p)

Why p-ref: with float32 the ULP at an absolute pressure of 101325 Pa is
2^-7 = 0.0078 Pa, so the quantisation noise is about 0.0023 Pa rms, i.e. an
82 dB SNR against a 25-30 Pa wall-pressure fluctuation. Storing (p - p-ref)
moves the exponent down to the fluctuation scale and gives ~1e-6 Pa resolution
for the same 4 bytes per value, i.e. effectively double-precision quality at
single-precision cost. The value of p-ref is recorded in the dataset
attribute wallsource-p-ref; add it back if you need absolute pressures.

Note on quad-deg: it is the polynomial DEGREE integrated exactly, not
(deg+1) points per direction. PyFR picks the stored rule with the smallest
number of points whose degree is >= quad-deg. For a quad face with
flux-pts = gauss-legendre:
    quad-deg 1      ->  1 point /face
    quad-deg 2-3    ->  4 points/face
    quad-deg 4-5    ->  9 points/face
    quad-deg 6-7    -> 16 points/face   == the solver's own face flux points
                                           for order 3
    quad-deg 8-9    -> 25 points/face
With order 3 the DG pressure on a face has 4x4 = 16 degrees of freedom, so
quad-deg 6 is information-complete; anything above it is pure redundancy.
quad-deg 3 (4 points/face) already integrates the face exactly.

Data volume: bytes_per_record = npts * nvars * itemsize, and the on-disk size
is bytes_per_record * fs * duration. For reference, with dt = 2e-8 and
nsteps = 1000 the sampling rate is 50 kHz, so 0.05 s of physical time with
quad-deg 6 costs about 1.4 GB for the 8484-face cavity wall, and about 2.8 GB
if the three no-slip plate strips (shearfront/shearback/shearside, 8924 faces)
are added, giving 17408 faces in total.

--------------------------------------------------------------------------
OUTPUT (HDF5, written by the root rank only)
--------------------------------------------------------------------------
/<dset>        (ntime, npts)       wall pressure; (ntime, npts, nvars) for
                                   fields = all
/<dset>_t      (ntime,)            sample times [s]  (dim scale for axis 0)
/<dset>_p      (npts, ndim)        point coordinates (dim scale for axis 1)
/<dset>_dA     (npts,)             areas
/<dset>_n      (npts, ndim)        outward unit normals
/<dset>_q      (npts,)             quadrature point index within its face
/<dset>_eidx   (npts,)             GLOBAL element index the point came from
/<dset>_etype  (npts,)             element type index (into mesh.etypes)
Attributes: wallsource-surface / -quad-deg / -fields / -npts / -sum-dA /
            -sum-dAn / -point-stride, plus mesh-uuid

Reading one point:  f['wall'][:, k]   coords f['wall_p'][k]   area f['wall_dA'][k]

The point ordering is global and deterministic, sorted by
(element type index, face index, global element index, in-face point index).
It is therefore unchanged when the MPI rank count changes or when the run is
restarted, so time series can be appended across restarts.
--------------------------------------------------------------------------
"""
from collections import defaultdict

import numpy as np

from pyfr.mpiutil import get_comm_rank_root, mpi
from pyfr.nputil import npeval
from pyfr.plugins.base import BaseSolnPlugin, DatasetAppender, open_hdf5_a
from pyfr.quadrules.surface import SurfaceIntegrator
from pyfr.regions import parse_region_expr
from pyfr.util import first


class WallSourcePlugin(BaseSolnPlugin):
    name = 'wallsource'
    # Only euler / navier-stokes: this plugin relies on rho/p and on the
    # semantics of con_to_pri / diff_con_to_pri.
    systems = ['euler', 'navier-stokes']
    formulations = ['dual', 'std']
    dimensions = [2, 3]

    # ------------------------------------------------------------------ init
    def __init__(self, intg, cfgsect, suffix=None, *args, **kwargs):
        super().__init__(intg, cfgsect, suffix)
        comm, rank, root = get_comm_rank_root()

        self.elementscls = intg.system.elementscls

        # Primitive variables and their indices
        privars = list(first(intg.system.ele_map.values()).privars)
        self.privars = privars
        self._vidx = [i for i, v in enumerate(privars) if v in 'uvw'[:self.ndims]]
        self._pidx = privars.index('p')
        self._ridx = privars.index('rho')
        consts = self.cfg.items_as('constants', float)
        self._gam1 = consts.get('gamma', 1.4) - 1

        # Configuration
        self.tstart = self.cfg.getfloat(cfgsect, 'tstart', 0.0)
        # NOTE: the 3.1 release BasePlugin does not provide self.nsteps;
        # each plugin reads it from its own config section.
        self.nsteps = self.cfg.getint(cfgsect, 'nsteps') \
            if self.cfg.hasopt(cfgsect, 'nsteps') else None
        self.dt = self.cfg.getfloat(cfgsect, 'dt') if self.cfg.hasopt(cfgsect, 'dt') else None
        if self.nsteps is None and self.dt is None:
            raise ValueError('one sampling cadence is required: nsteps or dt')
        if not self.cfg.hasopt(cfgsect, 'quad-deg') and \
           not any(k.startswith('quad-deg-') for k in self.cfg.items(cfgsect)):
            raise ValueError('quad-deg (face quadrature degree) is required')
        self.want_dpdt = self.cfg.getbool(cfgsect, 'write-dpdt', False)
        self.fields = self.cfg.get(cfgsect, 'fields', 'p')
        if self.fields not in ('p', 'all'):
            raise ValueError("fields must be 'p' or 'all'")
        # In-face quadrature point thinning: merge every `stride` points into
        # one (area vectors are summed, the position of the kept point is used).
        self.stride = self.cfg.getint(cfgsect, 'point-stride', 1)
        if self.stride < 1:
            raise ValueError('point-stride must be >= 1')
        self.fpdtype = {'single': np.float32,
                        'double': np.float64}[self.cfg.get(cfgsect, 'precision', 'single')]
        self.dset = self.cfg.get(cfgsect, 'file-dataset', 'wall')
        self.fname = self.cfg.get(cfgsect, 'file')

        # Pressure offset: the stored quantity is (p - p-ref). Storing the
        # fluctuation instead of the absolute pressure costs nothing and makes
        # float32 resolve ~1e-6 Pa instead of ~8e-3 Pa (the ULP at 101325 Pa).
        # Accepts a plain number or an expression over [constants], e.g. p_inf.
        try:
            self.pref = self.cfg.getfloat(cfgsect, 'p-ref', 0.0)
        except ValueError:
            self.pref = float(npeval(self.cfg.get(cfgsect, 'p-ref'), consts))

        if self.fields == 'all':
            self._oidx = list(range(len(privars)))
        else:
            self._oidx = [self._pidx]

        # Boundary names. The release's BoundaryRegion accepts a single name,
        # so a comma separated list (braces optional) is split here and the
        # per-name face sets are fused further down.
        snames = str(self.cfg.get(cfgsect, 'surface'))
        if '(' in snames:
            self.surfaces = [snames]     # geometric shape: keep as one expression
        else:
            self.surfaces = [s.strip().removeprefix('bc/')
                             for s in snames.strip('{}').split(',') if s.strip()]

        # No-slip correction: decided by the BC type(s) behind `surface`
        self.noslip = self.cfg.getbool(cfgsect, 'no-slip', True)
        if '(' in snames:
            self.noslip = False          # geometric surface: BC type unknown
            if rank == root:
                print('[wallsource] note: surface is a geometric shape, BC type '
                      'unknown -> treating as non-no-slip')
        elif self.noslip:
            bcs = [self.cfg.get(f'soln-bcs-{nm}', 'type')
                   for nm in self.surfaces if self.cfg.hasopt(f'soln-bcs-{nm}', 'type')]
            self.noslip = bool(bcs) and all(str(b).startswith('no-slp') for b in bcs)
            if rank == root and not self.noslip:
                print('[wallsource] note: treating as non-no-slip '
                      '(surface=%s, BC type=%s)' % (snames, bcs or 'not found'))

        # ---- Surface discretisation
        mesh = intg.system.mesh
        elemap = intg.system.ele_map
        self.emap = {k: i for i, k in enumerate(elemap)}
        # Fuse the requested boundaries into a single face set.
        #
        # IMPORTANT: for a boundary name we take the faces ON that boundary via
        # mesh.bcon, and deliberately do NOT use
        # parse_region_expr(name).surface_faces(mesh). That call returns the
        # boundary of the whole element LAYER adjacent to the boundary -- a
        # closed shell that is roughly twice the wall area and has sum dA.n = 0
        # -- which is the right thing for a permeable control surface (what the
        # built-in fwh wants) but wrong for the solid-wall loading dipole.
        # mesh.bcon is a Connectivity that yields (etype, eidx, fidx) per face,
        # exactly as BoundaryRegion.interior_eles() uses it.
        #
        # NOTE: mesh.bcon is PER-RANK.  readers/native.py only stores a boundary
        # that actually has faces in this rank's partition:
        #     for k, v in bcon.items():
        #         if v:
        #             self.mesh.bcon[codec[k][3:]] = v
        # so a requested name that is missing from mesh.bcon here means "this
        # rank owns no face of it", NOT "the boundary does not exist".  Raising
        # on it aborts the whole job from whichever ranks happen to have no face
        # of that boundary.  Existence is checked collectively against the
        # codec, which is global (read once and broadcast to every rank).
        eset = defaultdict(list)
        for nm in self.surfaces:
            if '(' in nm:
                # geometric region: its surface is what we want
                rgn = parse_region_expr(nm, mesh.raw.get('regions'))
                for (etype, fidx), eidxs in rgn.surface_faces(mesh).items():
                    eset[etype, fidx].extend(eidxs)
            else:
                # boundary name: whatever faces of it this rank happens to own
                for etype, eidx, fidx in mesh.bcon.get(nm, ()):
                    eset[etype, fidx].append(eidx)
        surfs = [(et, fx, np.unique(np.asarray(v, dtype=np.int64)))
                 for (et, fx), v in sorted(eset.items())]

        # The codec is global, so this test gives the same answer on every rank
        missing = [nm for nm in self.surfaces
                   if '(' not in nm and f'bc/{nm}' not in mesh.codec]
        if missing:
            raise ValueError('unknown boundary(ies): %s. Available: %s'
                             % (', '.join(missing),
                                ', '.join(sorted(c.removeprefix('bc/')
                                                 for c in mesh.codec
                                                 if c.startswith('bc/')))))

        # A rank owning no face of the surface is legitimate; only a surface
        # that is empty on EVERY rank is an error.  Collective, so all ranks
        # raise together instead of deadlocking the others.
        if not comm.allreduce(bool(eset), op=mpi.LOR):
            raise ValueError('empty surface: no faces selected on any rank')

        self.si = SurfaceIntegrator(self.cfg, cfgsect, elemap, surfs)

        # Globally consistent element type indexing (from the mesh file, so it
        # is identical on every rank)
        etypes = list(getattr(mesh, 'etypes', None) or intg.system.ele_types)
        eidx_of = {e: i for i, e in enumerate(etypes)}
        g2l = {et: mesh.eidxs[et] for et in mesh.eidxs}

        # This rank's point list; key = (etype idx, face idx, global elem, in-face idx)
        self._blk = []
        kk, xl, wl = [], [], []
        for et, fx in sorted(self.si.eidxs, key=lambda k: (eidx_of[str(k[0])], k[1])):
            m0 = self.si.m0[et, fx]
            qw = self.si.qwts[et, fx]
            for i, eidx in enumerate(self.si.eidxs[et, fx]):
                pn = self.si.norms[et, fx][i]      # (nquad, neles, ndim)
                pl = self.si.locs[et, fx][i]       # (nquad, ndim, neles)
                nel, nq = len(eidx), len(qw)
                if pn.shape != (nq, nel, self.ndims) or pl.shape != (nq, self.ndims, nel):
                    raise RuntimeError('unexpected surface array shape: %s f%d %s %s'
                                       % (et, fx, pn.shape, pl.shape))
                dAn = pn * qw[:, None, None]       # area vector dA*n
                x = pl.transpose(0, 2, 1)          # -> (nquad, neles, ndim)
                ge = g2l[et][eidx]                 # global element numbers
                # Thinning: merge every `stride` quadrature points into one
                # (sum the area vectors, keep the position of the kept point)
                if self.stride > 1:
                    if nq % self.stride:
                        raise ValueError('%d in-face quadrature points not divisible '
                                         'by point-stride=%d (%s f%d)'
                                         % (nq, self.stride, et, fx))
                    nqk = nq // self.stride
                    dAn = dAn.reshape(nqk, self.stride, nel, self.ndims).sum(axis=1)
                    x = x[np.arange(nqk)*self.stride]
                    m0 = m0[np.arange(nqk)*self.stride]
                    nq = nqk
                # Flattening order index = q*neles + e, matching the order used
                # by PyFR internally for m0 @ soln
                xl.append(x.reshape(-1, self.ndims))
                wl.append(dAn.reshape(-1, self.ndims))
                kk.append(np.column_stack([
                    np.full(nq*nel, eidx_of[et]),   # element type
                    np.full(nq*nel, fx),            # face index
                    np.tile(ge, nq),                # global element index
                    np.repeat(np.arange(nq), nel),  # in-face point index
                ]))
                self._blk.append({'et': et, 'eidx': eidx, 'm0': m0, 'nq': nq, 'nel': nel})
        KEY = np.vstack(kk) if kk else np.zeros((0, 4), dtype=np.int64)
        XL = np.vstack(xl) if xl else np.zeros((0, self.ndims))
        WL = np.vstack(wl) if wl else np.zeros((0, self.ndims))
        self._nloc = len(XL)

        # Gather everything on the root rank for a global deterministic sort
        # NOTE: root is the rank number 0, so this must be "rank == root";
        # a bare "if root:" is False on rank 0 and silently skips the whole
        # geometry/file setup block.
        allp = comm.gather((KEY, XL, WL), root=root)
        self._perm, self.t_last = None, -np.inf
        if rank == root:
            KEYG = np.vstack([p[0] for p in allp])
            XG = np.vstack([p[1] for p in allp])
            WG = np.vstack([p[2] for p in allp])
            if len(np.unique(KEYG, axis=0)) != len(KEYG):
                raise RuntimeError('duplicate surface point keys (face enumerated twice?)')
            order = np.lexsort((KEYG[:, 3], KEYG[:, 2], KEYG[:, 1], KEYG[:, 0]))

            npts = len(XG)
            dA = np.linalg.norm(WG, axis=1)
            if np.any(dA <= 0):
                raise RuntimeError('zero-area surface element encountered')
            self.npts, self._perm = npts, order

            outf = open_hdf5_a(self.fname)
            have = self.dset in outf and len(outf[self.dset]) > 0
            if have:
                # Continuation: verify the point set matches and pick up the
                # last stored time so no duplicate timestamp is written
                if not np.allclose(outf[f'{self.dset}_p'][:], XG[order]):
                    raise ValueError('existing file has a different point set for '
                                     'this surface: use another file or delete it')
                tp = outf[f'{self.dset}_t'][:]
                if len(tp):
                    self.t_last = float(tp[-1])
                print('[wallsource] continuation: %d samples already present, '
                      'last time %.6f s' % (len(tp), self.t_last))
            else:
                nvar = len(self._oidx) + (1 if self.want_dpdt else 0)
                shape = (npts,) if nvar == 1 else (npts, nvar)
                chunk = max(1, 1024**2 // max(int(8*np.prod(shape)), 1))
                d = outf.create_dataset(self.dset, (0, *shape), self.fpdtype,
                                        chunks=(chunk, *shape), maxshape=(None, *shape))
                t = outf.create_dataset(f'{self.dset}_t', (0,), float,
                                        chunks=(min(chunk, 1024),), maxshape=(None,))
                p = outf.create_dataset(f'{self.dset}_p', data=XG[order])
                outf.create_dataset(f'{self.dset}_dA', data=dA[order])
                outf.create_dataset(f'{self.dset}_n', data=WG[order]/dA[order, None])
                outf.create_dataset(f'{self.dset}_q', data=KEYG[order, 3].astype(np.int32))
                outf.create_dataset(f'{self.dset}_eidx', data=KEYG[order, 2])
                outf.create_dataset(f'{self.dset}_etype', data=KEYG[order, 0].astype(np.int16))
                t.make_scale('t'); p.make_scale('pts')
                d.dims[0].attach_scale(t); d.dims[1].attach_scale(p)
                outf.attrs['wallsource-surface'] = snames
                outf.attrs['wallsource-quad-deg'] = self.cfg.getint(cfgsect, 'quad-deg', 0)
                outf.attrs['wallsource-fields'] = ','.join(
                    [self.privars[i] for i in self._oidx] + (['dpdt'] if self.want_dpdt else []))
                outf.attrs['wallsource-npts'] = npts
                outf.attrs['wallsource-sum-dA'] = float(dA.sum())
                outf.attrs['wallsource-sum-dAn'] = WG.sum(axis=0)
                outf.attrs['wallsource-point-stride'] = self.stride
                outf.attrs['wallsource-p-ref'] = self.pref
                if getattr(intg, 'mesh_uuid', None) is not None:
                    outf.attrs['mesh-uuid'] = intg.mesh_uuid

                # Bytes per record; the data rate is bytes_per_record * fs
                brec = npts*nvar*self.fpdtype().itemsize
                print('[wallsource] %d surface points (point-stride=%d), %d variables, '
                      'file %s, dataset /%s' % (npts, self.stride, nvar, self.fname, self.dset))
                print('[wallsource]   sum|dA| = %.8f m^2' % dA.sum())
                print('[wallsource]   sum dA.n = (%+.8f, %+.8f, %+.8f) m^2' % tuple(WG.sum(axis=0)))
                print('[wallsource]   |dA| min/median/max = %.3e / %.3e / %.3e m^2'
                      % (dA.min(), np.median(dA), dA.max()))
                print('[wallsource]   %.2f KB per record; data rate = %.2f KB * fs[Hz]'
                      % (brec/1024, brec/1024))
                if self.dt is not None:
                    print('[wallsource]   with dt=%.3g s: fs=%.1f kHz -> %.2f MB per second '
                          'of physical time' % (self.dt, 1/self.dt/1e3, brec/self.dt/1e6))
                else:
                    print('[wallsource]   with nsteps=%d: data rate = %.2f KB * fs, where '
                          'fs = 1/(nsteps * dt_solver)' % (self.nsteps, brec/1024))
                print('[wallsource]   check: sum dA.n is 0 for a closed surface; for an open '
                      'one it equals minus the opening area vector')
                if self.pref:
                    print('[wallsource]   pressure stored as (p - %.8g Pa); add p-ref back for '
                          'absolute values' % self.pref)

            # The appenders are needed in both branches (append mode)
            self._t = DatasetAppender(outf[f'{self.dset}_t'])
            self._samps = DatasetAppender(outf[self.dset])

        # The sampling gate must be identical on all ranks, otherwise the
        # gather below would mismatch or deadlock
        self.t_last = comm.bcast(self.t_last, root=root)

    # ----------------------------------------------------------- sampling
    def _local_sample(self, intg):
        """Samples in this rank's local point order, shape (nloc, nvar)."""
        nvar = len(self._oidx) + (1 if self.want_dpdt else 0)
        out = np.empty((self._nloc, nvar))
        dsoln = intg.dt_soln if self.want_dpdt else None
        pos = 0
        for b in self._blk:
            et, ei = b['et'], b['eidx']
            soln = intg.soln[self.emap[et]][..., ei]
            s = b['m0'] @ soln.transpose(1, 0, 2)            # (nquad, nvars, neles)
            pris = np.array(self.elementscls.con_to_pri(s, self.cfg))
            if self.noslip:
                vmag = np.sum(pris[self._vidx]**2, axis=0)
                pris[self._vidx] = 0
                pris[self._pidx] = pris[self._pidx] + 0.5*self._gam1*pris[self._ridx]*vmag
            # Store the pressure fluctuation; dp/dt is unaffected by a constant
            if self.pref:
                pris[self._pidx] = pris[self._pidx] - self.pref
            npt = b['nq']*b['nel']
            for k, oi in enumerate(self._oidx):
                out[pos:pos + npt, k] = pris[oi].reshape(-1)
            if self.want_dpdt:
                s_t = b['m0'] @ dsoln[self.emap[et]][..., ei].transpose(1, 0, 2)
                pris_t = np.array(self.elementscls.diff_con_to_pri(s, s_t, self.cfg))
                out[pos:pos + npt, len(self._oidx)] = pris_t[self._pidx].reshape(-1)
            pos += npt
        return out

    def __call__(self, intg):
        if intg.tcurr < self.tstart:
            return
        if self.nsteps is not None and intg.nacptsteps % self.nsteps:
            return
        if self.dt is not None and intg.tcurr - self.dt < self.t_last - self.tol:
            return
        self.t_last = intg.tcurr

        comm, rank, root = get_comm_rank_root()
        vloc = self._local_sample(intg)
        parts = comm.gather(vloc, root=root)
        if rank != root:
            return

        # The gathered parts are concatenated in the same UNSORTED point order
        # as XG, and self._perm is the lexsort permutation with the convention
        # S = U[perm] (that is exactly what the static arrays above use:
        # create_dataset(..., data=XG[order])).  So the sorted sample at slot i
        # is U[perm[i]] -- a GATHER.
        #
        # Writing it as a scatter instead (vcan[perm[o:o+len(v)]] = v) gives the
        # INVERSE permutation, which happens to be the identity only when the
        # already-nearly-sorted rank concatenation is globally sorted -- i.e.
        # for a single rank.  With more than one rank it silently scrambles the
        # values relative to wall_p/wall_dA/wall_n, leaving the geometry correct
        # and every scalar field wrong.
        vcan = np.vstack(parts)[self._perm].astype(self.fpdtype)
        self._t(intg.tcurr)
        self._samps(vcan[:, 0] if vcan.shape[1] == 1 else vcan)

    def finalise(self, intg):
        if getattr(self, '_t', None) is not None:
            self._t.flush()
            self._samps.flush()
        super().finalise(intg)
