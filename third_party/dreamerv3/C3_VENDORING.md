# DreamerV3 vendored source

This directory contains the complete tracked source snapshot used by C3
training, copied from `https://github.com/danijar/dreamerv3.git` at commit
`e3f02248693a79dc8b0ebd62c93683888ddaccfe`.

The upstream files are unmodified and remain under the MIT license in
`LICENSE`. C3's graph encoder, structured decoder, masked joint policy,
Habitat bridge, training orchestration, and evaluation code live under
`graph_scorer/`; they import the RSSM, imagination, replay, and actor-critic
foundations from this pinned snapshot.

`deploy/dreamer/upstream_source.lock.json` records the expected commit and
content hashes checked before every training or scoring run. The vendored
directory intentionally excludes upstream Git metadata.
