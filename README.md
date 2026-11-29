## OpenCV: Open Source Computer Vision Library

## Form Focus Android binary fork

This repository contains the committed source used to build the Form Focus
custom Android OpenCV binary. The maintained implementation is on the
`FORM-FOCUS-MASTER` branch. This summary is limited to source, public headers,
and commit history visible in this repository.

### Binary-facing changes

* `TrackerMIL` reuses tracking buffers, hardens initialization, and exposes
  captured-image timestamp entry points for initialization and updates.
* Timestamp-aware MIL updates keep the image-time watermark monotonic.
  Replayed or non-advancing frames can localize without training appearance,
  advancing velocity, or confirming recovery.
* MIL search expansion uses motion-aware bounds, while recovery and candidate
  verification retain explicit miss and unsafe-geometry behavior.
* Shared tracker geometry preserves the seed aspect ratio and bounds expansion
  relative to the seed box. Successful output boxes receive output-only One
  Euro smoothing while raw search and classifier state stay unsmoothed.
* `TrackerNano` and `TrackerVit` expose caller-owned temporal-state update paths
  for serialized detector resources. Their APIs define timestamp, reset,
  geometry, miss, and exception behavior in the public tracking header.
* The Nano and ViT paths accept documented full-frame inputs, including Android
  RGBA where declared, and perform their crop, normalization, and tracking-state
  updates inside the native implementation.
* Video-module build files include the added shared tracker smoothing support.

The exact maintained delta can be reviewed with
`git diff upstream/4.x...FORM-FOCUS-MASTER`. The primary public API changes are
in
[`modules/video/include/opencv2/video/tracking.hpp`](modules/video/include/opencv2/video/tracking.hpp),
and the shared geometry and smoothing implementation is in
[`modules/video/src/tracking/detail/tracker_box_smoothing.hpp`](modules/video/src/tracking/detail/tracker_box_smoothing.hpp).


### Resources

* Homepage: <https://opencv.org>
  * Courses: <https://opencv.org/courses>
* Docs: <https://docs.opencv.org/4.x/>
* Q&A forum: <https://forum.opencv.org>
  * previous forum (read only): <http://answers.opencv.org>
* Issue tracking: <https://github.com/opencv/opencv/issues>
* Additional OpenCV functionality: <https://github.com/opencv/opencv_contrib>
* Donate to OpenCV: <https://opencv.org/support/>


### Contributing

Please read the [contribution guidelines](https://github.com/opencv/opencv/wiki/How_to_contribute) before starting work on a pull request.

#### Summary of the guidelines:

* One pull request per issue;
* Choose the right base branch;
* Include tests and documentation;
* Clean up "oops" commits before submitting;
* Follow the [coding style guide](https://github.com/opencv/opencv/wiki/Coding_Style_Guide).

### Additional Resources

* [Submit your OpenCV-based project](https://form.jotform.com/233105358823151) for inclusion in Community Friday on opencv.org
* [Subscribe to the OpenCV YouTube Channel](http://youtube.com/@opencvofficial) featuring OpenCV Live, an hour-long streaming show
* [Follow OpenCV on LinkedIn](http://linkedin.com/company/opencv/) for daily posts showing the state-of-the-art in computer vision & AI
* [Apply to be an OpenCV Volunteer](https://form.jotform.com/232745316792159) to help organize events and online campaigns as well as amplify them
* [Follow OpenCV on Mastodon](http://mastodon.social/@opencv) in the Fediverse
* [Follow OpenCV on Twitter](https://twitter.com/opencvlive)
* [OpenCV.ai](https://opencv.ai): Computer Vision and AI development services from the OpenCV team.
