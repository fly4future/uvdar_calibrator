"""
What each diagnostic plot shows, for the page to print under it.

Plain-language text. Where it says how to use a plot, it only repeats what
Scaramuzza's OCamCalib tutorial says (``OCAMCALIB_TUTORIAL_URL``): the
tutorial gives little guidance on reading the plots, and advice beyond it
could be wrong. Kept apart from ``plots`` so the web server can serve the
texts without importing matplotlib.
"""

OCAMCALIB_TUTORIAL_URL = (
    "https://sites.google.com/site/scarabotix/"
    "ocamcalib-omnidirectional-camera-calibration-toolbox-for-matlab"
)

PLOT_DESCRIPTIONS = {
    "Reprojection": (
        "One panel per accepted sample. Red crosses (+) mark where the detector "
        "found each LED; circles (o) mark where the calibrated model puts the same "
        "LEDs, using the lens model and the board position solved for that sample. "
        "The distance between a cross and its circle is that LED's reprojection "
        "error. The red circle is the center of distortion found by the center "
        "search: the search starts in the middle of the image and moves the center "
        "to wherever the reprojection error is smallest, so it is normally not in "
        "the middle. Pick a sample number above the plot to see it large, next to "
        "a close-up of the grid."
    ),
    "Error analysis": (
        "Every LED of every accepted sample as one point: how far its detected "
        "position is from where the model puts it, in pixels (horizontal axis: "
        "along the image rows, vertical axis: along the columns). Each sample has "
        "its own color (six colors, repeating), so the spread of the reprojection "
        "error over all samples is visible at once. The OCamCalib tutorial reports "
        "very good calibrations with a reprojection error below 0.5 pixels."
    ),
    "Projection function": (
        "Top: the lens polynomial f(rho) found by the calibration, where rho is the "
        "distance in pixels from the center of distortion, drawn from 0 to half the "
        "image width. Bottom: for each such distance, the angle between the ray "
        "that pixel sees and the horizon, in degrees. If the result is not "
        "satisfactory, the OCamCalib tutorial suggests trying a lower or higher "
        "polynomial order (the --taylor_order option, default 4)."
    ),
    "Extrinsics": (
        "Every accepted sample's board where the calibration placed it relative to "
        "the camera (the black triangle at the origin), in millimetres, labelled "
        "with the sample number. The OCamCalib tutorial recommends samples that "
        "together cover the whole visible area of the camera."
    ),
}
