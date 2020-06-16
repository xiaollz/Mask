import cv2
import numpy as np
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--mask1', default='guidemask_1.png', type=str,
                    help='Up mask.')
parser.add_argument('--mask2', default='guidemask_2.png', type=str,
                    help='Bot mask.')
parser.add_argument('--guide', default='guide_3.png', type=str,
                    help='Where to save the generated guide.')     

def generate_guide_on_mask(masks):
    fore = masks[0]
    back = masks[0] - masks[1]
    rst = masks[0] / 255 * 100 + masks[1] / 255 * 150
    return rst

if __name__ == "__main__":
    args = parser.parse_args()

    mask_1 = cv2.imread(args.mask1)
    mask_2 = cv2.imread(args.mask2)

   #  for bot mask with unrelated objects, do:
   #  mask = cv2.imread("guide_mask_bot_full.png")
   #  mask_in = cv2.imread("guide_mask_in.png")
   #  mask_out = mask - mask_in
   #  cv2.imwrite("guide_mask_bot.png", mask_out)

    mask_1_ds = cv2.resize(mask_1, (80, 60))
    mask_2_ds = cv2.resize(mask_2, (80, 60))
    #mask_3_ds = cv2.resize(mask_3, (80, 60))
    mask_1_ds = mask_1_ds // 255 * 255
    mask_2_ds = mask_2_ds // 255 * 255
    #mask_3_ds = mask_3_ds // 255 * 255
    
    masks = [mask_1_ds, mask_2_ds]
    guide = generate_guide_on_mask(masks)
    cv2.imwrite(args.guide, guide)