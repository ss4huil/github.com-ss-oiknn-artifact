# Vendored EzPC FSS Dependency

This directory contains a vendored subset of the EzPC FSS library required to build the secure kNN protocol.

## Origin

- Repository: https://github.com/MSRConnest/EzPC/tree/master/FSS
- Commit: `91c31177c1143fb01c07e5c00fd2b4d4ccf57a99`

## Contents

The full `FSS/src/` tree is included, together with its `deps/cryptoTools` subtree. This provides the DCF/DCF key-generation, communication (`Peer`), and finite-field utilities used by the protocol.

## Patch Applied

`src/comms.h` has been patched to add `Peer::setSocketBufferSizes(int sndbuf, int rcvbuf)`, which the kNN network binary uses to tune socket buffer sizes. The patch is a small inline method addition inside the `Peer` class.

## License

The original EzPC/FSS code is released under the MIT license. The same license applies to this vendored copy.
