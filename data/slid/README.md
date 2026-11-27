# SLID data

Obtain SLID images and Annotations.csv from the original source: https://github.com/xumingyu-hub/SLID
Put Annotations.csv here and images in Original_Slit-lamp_Images/.
Annotations.csv must retain its original row order and contain filename, attributes, shape_coordinates.
The code reads JSON region/lesion metadata and pupil contours from these columns.
The supplied splits/ train.csv, val.csv, test.csv preserve image names, binary labels and expected crop paths.
Counts: 1381 / 461 / 461. Label 0 is target-negative and may include other anterior-segment findings; label 1 is cataract.
Raw images/annotations are supplied by the original authors, not bundled here.
