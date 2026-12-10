"""Download the ImageNet backbones used by training (VGG-16 perceptual loss) and evaluation
(AlexNet for LPIPS, Inception-v3 for FID/KID) into the torch hub cache."""
import torchvision

for name, fn in (('vgg16', lambda: torchvision.models.vgg16(weights='IMAGENET1K_V1')),
                 ('alexnet', lambda: torchvision.models.alexnet(weights='IMAGENET1K_V1')),
                 ('inception_v3', lambda: torchvision.models.inception_v3(weights='IMAGENET1K_V1'))):
    fn()
    print('ok', name, flush=True)
