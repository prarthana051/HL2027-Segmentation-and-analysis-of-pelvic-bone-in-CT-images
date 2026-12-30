import numpy as np
import SimpleITK as sitk

def get_image_from_path(image_path):

    image = sitk.ReadImage(image_path, sitk.sitkFloat32)
    return image

def get_mask_from_path(mask_path):
    mask = sitk.ReadImage(mask_path, sitk.sitkUInt8)

    return mask

def resample_image(image, new_spacing,is_mask=False):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(np.round(original_size[i] * (original_spacing[i] / new_spacing[i])))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetSize(new_size)
    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(-1000)
    resampled_image = resampler.Execute(image)

    return resampled_image


def clip_HU_values(image, min_HU=-200, max_HU=1000):
    clipped_image = sitk.Clamp(image, lowerBound=min_HU, upperBound=max_HU)
    return clipped_image

def get_bone_mask(image, threshold=200):
    bone_mask = sitk.BinaryThreshold(image, lowerThreshold=threshold, upperThreshold=5000, insideValue=1, outsideValue=0)
    return bone_mask


def label_connected_components(mask):
    cc_filter = sitk.ConnectedComponentImageFilter()
    labeled_mask = cc_filter.Execute(mask)
    sorted_labeled_mask = sitk.RelabelComponent(labeled_mask, sortByObjectSize=True)
    return sorted_labeled_mask

def keep_largest_components(mask, num_components=1):
    labeled_mask = label_connected_components(mask)
    largest_components_mask = sitk.BinaryThreshold(labeled_mask, lowerThreshold=1, upperThreshold=num_components, insideValue=1, outsideValue=0)
    return largest_components_mask

def dilate_mask(mask, radius=2):
    dilated_mask = sitk.BinaryDilate(mask, [radius, radius, radius])
    return dilated_mask

def create_registration_mask(resampled_image,threshold=200):
    bone_mask = get_bone_mask(resampled_image, threshold)   
    largest_component_mask = keep_largest_components(bone_mask)
    dilated_mask = dilate_mask(largest_component_mask, radius=2)
    return dilated_mask

    

