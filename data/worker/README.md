# Radiation-worker data

Place Photo_Index_Deidentified.xlsx here (sheet: Model_Index), and the complete Photos/ tree alongside it.
Required index columns: Participant_ID, Image_ID, Label, Relative_Path. Eye may be retained.
Absolute_Path is not used; remove that machine-specific column from any public copy.
Do not include Source_Crosswalk_Restricted.xlsx or reorganization backups.

Included small files:
- dataset_manifest.csv: anonymous IDs, image-level label and relative path; required by the training helper.
- locked_split.csv: the fixed development/holdout assignment for all 936 photographs.
- segmentation_status.csv: the original 936-image segmentation outcomes; 912 succeeded.
- development_folds.csv: original validation-fold assignment for the 687 usable development images.
- cv_training.csv: original per-fold selected epochs/loss and validation metrics, needed to identify 11/45 refit epochs.

Label: negative or cataract. Numeric prediction labels: 0 = target-negative, 1 = lens opacity.
Relative_Path is relative to this data root, e.g. Photos/P0001/I00001.jpg.
Split = development or holdout. A participant belongs to one split and one validation fold.
Data are supplied separately by the authors; a public download location has not yet been assigned.
