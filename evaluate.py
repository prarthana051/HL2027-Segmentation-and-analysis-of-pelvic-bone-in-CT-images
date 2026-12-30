import SimpleITK as sitk

def compute_dice(maskA,maskB):
    overlap_filter=sitk.LabelOverlapMeasuresImageFilter()
    overlap_filter.Execute(maskA,maskB)
    return overlap_filter.GetDiceCoefficient()