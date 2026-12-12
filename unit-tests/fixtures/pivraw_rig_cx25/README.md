# A real CX-25 index: the camera-clock A/B gaps of a rig run

`Camera1.pivraw.idx` is the unedited `.idx` of one camera of a double-frame run recorded by PIVTOOLS Acquisition
at the anechoic boundary-layer rig on 12 Dec 2026 (run `BL_10`): Imager CX-25, Trigger DAQ, 2000 pairs at
`rate_hz` 9.0, header `max_rate_hz` 9.6 (the camera's read-back maximum), no frame lost, first frame id 24523.
Records are `<qQq` (host_ns, frame_id, camera_ns), 4000 of them, 96000 bytes.

Only the index is kept: the frames are 19 MB each. A test builds a run around it from a contract case (tiny frames,
a sparse data file of the right size) with the header facts above, so the alignment reads the real timestamps.

What it shows on the camera clock (`camera_ns`):

| gap | median | min | max | std |
|---|---|---|---|---|
| A -> B | 52.0015 ms | 52.0015 ms | 52.0016 ms | 0.00001 ms |
| B -> next A | 59.1086 ms | 59.1083 ms | 59.1087 ms | 0.00009 ms |

The header predicts A -> B = 1 / (2 x 9.6) = 52.0833 ms and B -> next A = 1 / 9.0 - 52.0833 = 59.0278 ms, so the
header-derived expectation is 0.082 ms from the measured constant while frame-to-frame jitter is about 0.0001 ms.
The same file is committed in pivtools-acquisition (`tests/fixtures/pivraw_rig_cx25/`); the two must stay identical.
