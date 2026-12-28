# UVDAR Calibrator

Calibrates UV-sensitive fisheye cameras (UVDAR) against a UV LED grid, using
[Scaramuzza's OCamCalib model](https://sites.google.com/site/scarabotix/ocamcalib-omnidirectional-camera-calibration-toolbox-for-matlab).
The result is a `calib_results.txt` in OCamCalib's text format.

<p align="center">
    <img alt="UV LED grid pattern, illuminated" src=".fig/led_grid_on.jpeg" width="400" />
</p>

- [UVDAR Calibrator](#uvdar-calibrator)
  - [Quick start](#quick-start)
  - [The calibration target](#the-calibration-target)
  - [Capturing a good set of views](#capturing-a-good-set-of-views)
  - [The calibration page](#the-calibration-page)
  - [Checking the result](#checking-the-result)
    - [Reprojection error](#reprojection-error)
    - [Forward view](#forward-view)
    - [Diagnostic plots](#diagnostic-plots)
  - [Running in Docker](#running-in-docker)
  - [Development](#development)
    - [Images](#images)
    - [Adding support for another camera](#adding-support-for-another-camera)

## Quick start

Run this on the robot (over SSH is fine; no monitor or keyboard needed):

```bash
mkdir -p calibration_output     # the result is saved here

docker run -d --rm --pull always --name uvdar_calibrator --network host --privileged \
  -e HOST_UID="$(id -u)" -e HOST_GID="$(id -g)" -v /dev:/dev \
  -v "$PWD/calibration_output:/calibration_output" \
  ghcr.io/fly4future/uvdar_calibrator:latest
```

Then open **http://&lt;robot&gt;:8080** in a browser on any computer, tablet or phone on
the same network. The container detects the robot's camera and starts its driver; if
there are several cameras, the page asks which one to calibrate.

1. Move the LED grid around in front of the camera. Frames are captured automatically,
   and a guide on the image shows where to put the grid next (the part of the image
   with the fewest samples).
2. When you have collected enough samples, the page says **Ready to calibrate**.
3. Press **CALIBRATE** and wait a few seconds for the calibration to be computed.
4. Press **Export & download**. The file is saved on the robot in
   `calibration_output/` as `calib_results_<camera>.txt` and downloaded by the browser.
5. Press **Quit** (or `docker stop uvdar_calibrator`) to stop the calibrator. To
   calibrate another camera, pick it with the camera button at the top, or run the command again.

The page has no login: anyone who can reach port 8080 on the robot can use it.

## The calibration target

The target is a non-square grid of UV LEDs emitting around 395 nm. The LEDs play the
role of a checkerboard's inner corners. The default grid is 6 x 4 squares (7 x 5 LEDs)
with 50 mm spacing; other sizes are set on the page.

<p align="center">
    <img alt="LED grid, unlit" src=".fig/led_grid_off.jpeg" width="32%" />
    <img alt="LED grid, lit" src=".fig/led_grid_on.jpeg" width="32%" />
    <img alt="LED grid, back side" src=".fig/led_grid_backside.jpeg" width="32%" />
</p>

Through a correctly built UV camera the grid shows up as small, distinct bright dots:

<p align="center">
    <img alt="Camera view of the LED grid" src=".fig/camera_view.jpg" width="480" />
</p>

A printed checkerboard works too (**Target** on
[the calibration page](#the-calibration-page)).

## Capturing a good set of views

The calibration is only as good as the variety of views. Aim for views where:

- the whole grid is visible and every LED is a small, unsaturated dot;
- the grid appears in every part of the image: centre, edges and corners;
- the grid is at different distances, from close up (filling much of the image) to far;
- the grid is tilted in different directions.

Hold the grid still for a moment in each position so a sharp frame is captured.

Frames that look like one already collected (same place, size and tilt) are rejected.
That is intended: it keeps the set varied instead of large. The page says it is ready
to calibrate once all four coverage bars are full and there are enough samples.

## The calibration page

![The calibration page](.fig/gui.png)

From top to bottom:

- **Camera** (the button next to the title, showing the current camera): opens the
  camera dialog, which also opens by itself while no camera runs. It lists the detected
  cameras, with **Use this camera** to start one's driver (the only one is started
  automatically); the camera in use has **Restart** (keeps the samples) and **Stop**.
  Under **Other ways to connect**, a camera the scan cannot see (a GigE Basler
  without host networking) can be started by its serial number or device-tree path, and
  a camera that is already publishing can be used by its **image topic**. **Driver
  logs** (top right) shows the driver's output.
- **Target**: grid size and LED spacing, applied when you press Enter or leave the
  field. Changing the number of squares drops the samples collected so far (they belong
  to another grid); changing only the spacing keeps them. **UV LEDs** or
  **Checkerboard** (a printed checkerboard whose inner corners match the grid size: a
  6 x 4 grid is a checkerboard of 7 x 5 squares). **Mirror image** (on by default) shows the camera image flipped left-right, so moving the target in front of the camera feels natural. It changes only what the page shows: detection, the calibration and the exported file always use the image as the camera driver delivers it, which is what UVDAR sees. Switching the target drops the samples.
  **Start/Pause capture** stops collecting;
  capture also pauses while calibrating.
- **Live image** with the detected LEDs numbered and the **PUT LED GRID HERE** guide.
  **Prev / Next** (or the arrow keys, or a click on a dot in the coverage map) browse
  the accepted samples, **Delete sample** removes a bad one, **↩ Back to live** returns
  to the camera. **Forward view**, after calibrating; see [Forward view](#forward-view).
- **Calibration progress**: whether you can calibrate yet and what to do next, and the
  **coverage bars**: how much of the needed range the samples cover, left-right (X),
  up-down (Y), in size (distance) and in tilt (Skew). Orange while short, blue when full.
- **Coverage map**: where the samples are in the image; bigger dots are closer views,
  darker ones more tilted. The orange ring marks where the guide wants the next one, the
  same place as the orange box on the image.
- **CALIBRATE** computes the calibration, from a few seconds to about a minute
  depending on the number of samples and the CPU. Calibrating before the page says
  ready asks for confirmation; treat that result as preliminary. The solve is
  OCamCalib's (center search, linear fit) followed by its "Calibration Refinement", a
  nonlinear fit of the whole model (`--no-refine` skips it). When it finishes, a
  dialog shows the mean reprojection error with **Export & download** and **Show
  plots**; the result also stays below the button.
- **Show plots** opens the [diagnostic plots](#diagnostic-plots); **Export & download**
  saves the calibration file on the robot and downloads it; **Clear samples** starts
  over.
- **Status line** (bottom): capture state, camera frame rate and how many frames
  were added, too similar to an earlier sample, or had no grid detected.

## Checking the result

Check the coverage before calibrating, the reprojection error and the forward view.

### Reprojection error

After solving, the model knows the lens and where the grid was in each sample, so it can
predict where every LED should appear. The reprojection error is the distance in pixels
between that prediction and where the LED was actually detected, averaged over all LEDs.

The OCamCalib tutorial reports very good calibrations with an error below 0.5 px; the
page notes this next to the result when the error is below that, and otherwise
shows only the number.

### Forward view

After calibrating, **Forward view** shows the image the way an ordinary (non-fisheye)
camera would see it, using the solved model. Straight edges should look straight: below,
the grid's rows and columns bow in the raw image (left) and are straight in the forward
view (right).

![Raw image (left) and forward view (right)](.fig/forward_view.png)

The view covers the central 90° by default (the FOV box widens it). It can never show
the whole fisheye image: a perspective view cannot reach 90° off the camera axis.

### Diagnostic plots

**Show plots** opens the plots, one tab each, rendered on the robot; **Open full size**
shows one in its own browser tab. Under the Reprojection tab, the sample numbers open
one sample large, next to a close-up of its grid (← and → step through them). Under
each plot the page explains what it shows; the text below is the same.

**Reprojection**: One panel per accepted sample. Red crosses (+) mark where the detector found each LED; circles (o) mark where the calibrated model puts the same LEDs, using the lens model and the board position solved for that sample. The distance between a cross and its circle is that LED's reprojection error. The red circle is the center of distortion found by the center search: the search starts in the middle of the image and moves the center to wherever the reprojection error is smallest, so it is normally not in the middle.

![Reprojection plot](.fig/plot_reprojection.png)

**Error analysis**: Every LED of every accepted sample as one point: how far its detected position is from where the model puts it, in pixels (horizontal axis: along the image rows, vertical axis: along the columns). Each sample has its own color (six colors, repeating), so the spread of the reprojection error over all samples is visible at once. The OCamCalib tutorial reports very good calibrations with a reprojection error below 0.5 pixels.

![Error analysis plot](.fig/plot_error_analysis.png)

**Projection function**: Top: the lens polynomial f(rho) found by the calibration, where rho is the distance in pixels from the center of distortion, drawn from 0 to half the image width. Bottom: for each such distance, the angle between the ray that pixel sees and the horizon, in degrees. If the result is not satisfactory, the OCamCalib tutorial suggests trying a lower or higher polynomial order (the --taylor_order option, default 4).

![Projection function plot](.fig/plot_projection_function.png)

**Extrinsics**: Every accepted sample's board where the calibration placed it relative to the camera (the black triangle at the origin), in millimetres, labelled with the sample number. The OCamCalib tutorial recommends samples that together cover the whole visible area of the camera.

![Extrinsics plot](.fig/plot_extrinsics.png)

## Running in Docker

The image contains ROS 2, the camera drivers and the calibrator. On start it runs the
web app (`config/start.sh`), which starts the zenoh router and its ROS node, detects
the connected cameras, writes the driver configuration from the templates in
`config/<camera>/`, and starts the driver in a detached tmux session
(`docker exec -it uvdar_calibrator tmux -L f4f attach` to look at it). **Quit** on the
page, or stopping the container, ends everything.

What the `docker run` flags in the [quick start](#quick-start) are for:

- `--pull always`: downloads the newest image if there is one. Without it, Docker keeps
  using the image it already has, even if that one is outdated. It needs internet access, so
  leave it out when the robot is offline.
- `--network host`: serves the page on the robot's port 8080, reaches network cameras
  (Basler) and makes the ROS topics visible from the host.
- `--privileged` and `-v /dev:/dev`: access to the camera devices (USB, video4linux,
  media, I2C) and to `/sys`, which is read to detect the camera.
- `-v "$PWD/calibration_output:/calibration_output"`: where the exported files end up.
- `-e HOST_UID=... -e HOST_GID=...`: the user that owns the exported files instead of
  root.

Options go after the image name, as arguments of `config/start.sh`, for example:

```bash
docker run ... ghcr.io/fly4future/uvdar_calibrator:latest \
  /ros2_ws/src/uvdar_calibrator/config/start.sh --port 9000 --device 40123456
```

`--port`, `--camera`/`--device` (which camera to start), `--topic` (use a camera that is
already publishing, without starting a driver), `--no-router` (a zenoh router is
already running), `--stream_fps` (lower it on a slow link) and the calibration settings
(`--n_sq_x`, `--spacing_mm`, `--min_db_size`, ...); see `--help`.

The camera scan finds:

- **libcamera** sensors from the device tree: a sensor is a node that is both an I2C
  client and a media/video device;
- **Basler** cameras through `pypylon`, by serial number.

## Development

Run your local checkout in the development container:

```bash
git clone git@github.com:fly4future/uvdar_calibrator.git
cd uvdar_calibrator
./docker-dev.sh          # build the calibrator from your checkout and start the web app
./docker-dev.sh bash     # or open a shell in the container
```

The checkout is mounted into the container, so changes are picked up on the next start
without rebuilding the image. Tests run inside the dev container:

```bash
./docker-dev.sh bash
cd src/uvdar_calibrator && for t in test/test_*.py; do python3 "$t" || break; done
```

### Images

There is one `Dockerfile` with two targets that share every layer up to the
calibrator's own source:

- the default (last) stage copies the source in and builds it. GitHub Actions
  publishes it as `ghcr.io/fly4future/uvdar_calibrator` on every push to `main`. To
  build it locally: `docker build -t uvdar_calibrator .`
- the `dev` stage, used by `./docker-dev.sh`, mounts the code at
  `/ros2_ws/src/uvdar_calibrator` and builds it on start.

### Adding support for another camera

1. Install or build the camera driver in the `Dockerfile`.
2. Add template configs and a tmuxinator session file (running only the driver) to
   `config/<camera>/`. They hold "good enough" settings for calibration (resolution,
   frame rate, exposure, ...) and placeholders for whatever depends on the specific
   camera, such as its identifier. The web app fills in the placeholders and starts the
   session with the result.
3. Teach `uvdar_calibrator/apps/camera_wizard.py` to find the camera and fill in its
   templates, and add its family to the page's camera form.
