#!/usr/bin/env python3
"""Convert an Athena++ gas-only, uniform-level .athdf prim snapshot to ATHGAS01.

Usage:
    python make_gas_ic.py disk.out1.00400.athdf gas_ic.bin

The resulting binary file is read by disk_planet_dust_gas_init.cpp.
Binary layout (little-endian):
    8 bytes: b'ATHGAS01'
    3 * int32: nx1, nx2, nx3
    1 * float64: snapshot time
    float64 arrays: x1v[nx1], x2v[nx2], x3v[nx3]
    float64 arrays: rho, press, vel1, vel2, vel3, each [nx3, nx2, nx1]
Velocities are unchanged from Athena++ output; their orbital-frame convention
is handled by the C++ initializer based on gas_ic_orbital_system.
"""

import argparse
import struct
from pathlib import Path

import h5py
import numpy as np


def as_string(value):
    if isinstance(value, bytes):
        return value.decode('utf-8').rstrip('\x00')
    return str(value).rstrip('\x00')


def load_gas(filename):
    with h5py.File(filename, 'r') as f:
        coord = as_string(f.attrs['Coordinates'])
        if coord != 'cylindrical':
            raise ValueError(f'Only cylindrical snapshots supported, got {coord!r}')

        size = np.asarray(f.attrs['RootGridSize'], dtype=np.int64)
        block_size = np.asarray(f.attrs['MeshBlockSize'], dtype=np.int64)
        if size.tolist() != [64, 32, 1]:
            raise ValueError(f'Expected gas grid [64,32,1], got {size.tolist()}. '
                             'Change the C++/Python expected size only after confirming the grids.')
        if np.any(f['Levels'][:] != 0) or int(f.attrs['MaxLevel']) != 0:
            raise ValueError('Refined .athdf grids are not supported by this converter.')
        nblock = int(f.attrs['NumMeshBlocks'])
        logical = np.asarray(f['LogicalLocations'][:], dtype=np.int64)
        if logical.shape != (nblock, 3):
            raise ValueError(f'Unexpected LogicalLocations shape: {logical.shape}')
        if np.any(size % block_size != 0):
            raise ValueError('MeshBlockSize does not divide RootGridSize')

        dataset_names = [as_string(s) for s in f.attrs['DatasetNames']]
        n_variables = [int(x) for x in f.attrs['NumVariables']]
        variable_names = [as_string(s) for s in f.attrs['VariableNames']]
        mapping = {}
        offset = 0
        for name, nvar in zip(dataset_names, n_variables):
            for index in range(nvar):
                mapping[variable_names[offset + index]] = (name, index)
            offset += nvar
        if offset != len(variable_names):
            raise ValueError('Inconsistent variable metadata')
        fields = ('rho', 'press', 'vel1', 'vel2', 'vel3')
        missing = set(fields) - set(mapping)
        if missing:
            raise ValueError(f'Missing gas primitive variables: {sorted(missing)}. '
                             'Use an .athdf with <output1> variable = prim, adiabatic EOS.')

        nx1, nx2, nx3 = (int(i) for i in size)
        sx1, sx2, sx3 = (int(i) for i in block_size)
        arrays = {key: np.empty((nx3, nx2, nx1), dtype='<f8') for key in fields}
        coords = {'x1v': np.empty(nx1, dtype='<f8'),
                  'x2v': np.empty(nx2, dtype='<f8'),
                  'x3v': np.empty(nx3, dtype='<f8')}
        touched = np.zeros((nx3, nx2, nx1), dtype=np.bool_)
        seen_coord = {key: np.zeros(len(val), dtype=bool) for key, val in coords.items()}

        for b in range(nblock):
            li, lj, lk = map(int, logical[b])
            i0, j0, k0 = li*sx1, lj*sx2, lk*sx3
            i1, j1, k1 = i0+sx1, j0+sx2, k0+sx3
            if i0 < 0 or j0 < 0 or k0 < 0 or i1 > nx1 or j1 > nx2 or k1 > nx3:
                raise ValueError(f'MeshBlock {b} extends outside the global grid')
            sl = np.s_[k0:k1, j0:j1, i0:i1]
            if touched[sl].any():
                raise ValueError(f'Overlapping MeshBlock {b}')
            touched[sl] = True
            for axis, offset, stop in [('x1v', i0, i1),
                                       ('x2v', j0, j1),
                                       ('x3v', k0, k1)]:
                block_axis = np.asarray(f[axis][b, :], dtype=np.float64)
                segment = coords[axis][offset:stop]
                already = seen_coord[axis][offset:stop]
                if np.any(already) and not np.allclose(segment[already], block_axis[already],
                                                      rtol=1e-6, atol=1e-9):
                    raise ValueError(f'Inconsistent {axis} in MeshBlock {b}')
                segment[:] = block_axis
                seen_coord[axis][offset:stop] = True
            for name in fields:
                ds_name, var_idx = mapping[name]
                block_values = np.asarray(f[ds_name][var_idx, b, :, :, :],
                                          dtype=np.float64)
                if block_values.shape != (sx3, sx2, sx1):
                    raise ValueError(f'Wrong shape for {name}: {block_values.shape}')
                arrays[name][sl] = block_values

        if not touched.all():
            raise ValueError('Incomplete coverage of global grid: missing MeshBlocks')
        if not all(v.all() for v in seen_coord.values()):
            raise ValueError('Incomplete coordinate coverage')
        for axis, vals in coords.items():
            if not np.all(np.isfinite(vals)):
                raise ValueError(f'{axis} includes non-finite values')
            if len(vals) > 1 and not np.all(np.diff(vals) > 0):
                raise ValueError(f'{axis} is not strictly increasing')
        for name, values in arrays.items():
            if not np.isfinite(values).all():
                raise ValueError(f'{name} contains NaN or infinity')
        if np.min(arrays['rho']) <= 0 or np.min(arrays['press']) <= 0:
            raise ValueError('rho and press must be strictly positive')

        return size, float(f.attrs['Time']), coords, arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('athdf', type=Path, help='Gas-only snapshot with prim variables')
    parser.add_argument('output', type=Path, help='Binary output, e.g. gas_ic.bin')
    args = parser.parse_args()
    size, time, coords, arrays = load_gas(args.athdf)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('wb') as out:
        out.write(b'ATHGAS01')
        out.write(struct.pack('<iii', *map(int, size)))
        out.write(struct.pack('<d', time))
        for axis in ('x1v', 'x2v', 'x3v'):
            np.ascontiguousarray(coords[axis], dtype='<f8').tofile(out)
        for name in ('rho', 'press', 'vel1', 'vel2', 'vel3'):
            np.ascontiguousarray(arrays[name], dtype='<f8').tofile(out)
    print(f'Success: {args.athdf} -> {args.output}')
    print('Grid: (nx1, nx2, nx3) =', tuple(int(s) for s in size))
    print(f'Original gas snapshot time: {time:.16g} [code time]')
    print(f'Gas density min/max: {arrays["rho"].min():.7g}/{arrays["rho"].max():.7g}')
    print(f'Gas pressure min/max: {arrays["press"].min():.7g}/{arrays["press"].max():.7g}')
    print('File size:', args.output.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
