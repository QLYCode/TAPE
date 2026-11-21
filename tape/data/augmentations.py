"""Small CTAugment compatibility layer for the Synapse loader."""

from .ctaugment import OPS


def cta_apply(pil_image, operations):
    if operations is None:
        return pil_image
    for operation, arguments in operations:
        pil_image = OPS[operation].f(pil_image, *arguments)
    return pil_image

