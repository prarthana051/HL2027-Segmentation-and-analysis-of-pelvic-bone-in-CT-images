import numpy as np
import SimpleITK as sitk

def est_lin_transf(fixed_image, moving_image,fixed_mask, moving_mask,transform,metric):

    if transform=="Rigid":
        Tf=sitk.Euler3DTransform()
    if transform=="Affine":
        Tf=sitk.AffineTransform(3)

    
     
    initial_transform = sitk.CenteredTransformInitializer(
        fixed_mask,
        moving_mask,
        Tf,
        sitk.CenteredTransformInitializerFilter.MOMENTS
    )

    registration_method = sitk.ImageRegistrationMethod()
    
    if metric=="Correlation":
        registration_method.SetMetricAsCorrelation()

    if metric=="MI":
        registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)

    if metric=="Mean Square":
        registration_method.SetMetricAsMeanSquares()

    if metric=="None":
        print("No metric specified")
    registration_method.SetMetricFixedMask(fixed_mask)
    registration_method.SetMetricMovingMask(moving_mask)
    registration_method.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4,gradientMagnitudeTolerance=1e-6,numberOfIterations=500)
    registration_method.SetOptimizerScalesFromPhysicalShift()
    registration_method.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    registration_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration_method.SetInterpolator(sitk.sitkLinear)
    registration_method.SetInitialTransform(initial_transform, inPlace=False)

    final_transform = registration_method.Execute(fixed_image, moving_image)
    print("Final metric value: {0}".format(registration_method.GetMetricValue()))
    print("Optimizer's stopping condition, {0}".format(registration_method.GetOptimizerStopConditionDescription()))
    return final_transform

def apply_lin_transf(fixed_image,moving_image,transform,is_mask=False):
    resampler= sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_image)
    resampler.SetTransform(transform)
    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(-1000)
    resampled_image = resampler.Execute(moving_image)
    return resampled_image


def  est_nl_transf(fixed_image,moving_image,fixed_mask,moving_mask,lin_transform):
    bspline=sitk.BSplineTransformInitializer(fixed_image,[6,6,4])
    registration_method = sitk.ImageRegistrationMethod()
    registration_method.SetMetricAsCorrelation()
    registration_method.SetMetricFixedMask(fixed_mask)
    registration_method.SetMetricMovingMask(moving_mask)
    registration_method.SetInterpolator(sitk.sitkLinear)
    registration_method.SetMovingInitialTransform(lin_transform)
    registration_method.SetInitialTransform(bspline,inPlace=True)
    registration_method.SetOptimizerAsLBFGSB(gradientConvergenceTolerance=1e-5, numberOfIterations=500)
    registration_method.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    registration_method.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration_method.Execute(fixed_image, moving_image)
    print("Final metric value: {0}".format(registration_method.GetMetricValue()))
    print("Optimizer's stopping condition, {0}".format(registration_method.GetOptimizerStopConditionDescription()))

    return(sitk.CompositeTransform([lin_transform,bspline]))

def apply_nl_transf(fixed_image,moving_image,transform,is_mask=False):
    resampler= sitk.ResampleImageFilter()
    resampler.SetReferenceImage(fixed_image)
    resampler.SetTransform(transform)
    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(-1000)
    resampled_image = resampler.Execute(moving_image)
    return resampled_image