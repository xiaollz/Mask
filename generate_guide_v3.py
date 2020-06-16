import cv2
import numpy as np
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--mask1', default='seg.png', type=str,
                    help='Up mask.')
parser.add_argument('--mask2', default='mask_seg.png', type=str,
                    help='Bot mask.')
parser.add_argument('--guide', default='guide.png', type=str,
                    help='Where to save the generated guide.')     

def generate_guide_on_mask(mask):
    fore = mask
    back = (1 - mask / 255) * 255

    rst = fore / 255 * 100 + back / 255 * 150
    return rst

if __name__ == "__main__":
    args = parser.parse_args()

    foremask = cv2.imread(args.mask1)
    mask = cv2.imread(args.mask2)

    fore_remove = foremask - mask

    fore_remove = cv2.resize(fore_remove, (80, 60))
    fore_remove = fore_remove // 255 * 255
    
    guide = generate_guide_on_mask(fore_remove)
    cv2.imwrite(args.guide, guide)