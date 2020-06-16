import cv2
import numpy as np
import argparse


parser = argparse.ArgumentParser()
parser.add_argument('--up', default='guide_mask_up.png', type=str,
                    help='Up mask.')
parser.add_argument('--bot', default='guide_mask_bot.png', type=str,
                    help='Bot mask.')
parser.add_argument('--guide', default='guidance.png', type=str,
                    help='Where to save the generated guide.')     

def generate_guide_on_mask(up, bot):
   image_array = np.array(up)  
   image2_array = np.array(bot)

   element_1 = [[255,255,255], [0,0,0], [0,0,0]]
   element_2 = [[255,0,0], [0,255,0], [0,0,255]]
   element_3 = [[255,0,0], [255,0,0], [255,0,0]]
   element_4 = [[0,0,255], [0,255,0], [255,0,0]]

   block_1 = np.tile(element_1, (image_array.shape[0],image_array.shape[1]))
   block_1 = block_1[0:image_array.shape[0], 0:image_array.shape[1]]
   result = image_array[:,:, 0] / 255 * block_1
   
   block_2 = np.tile(element_3, (image_array.shape[0],image_array.shape[1]) )
   block_2 = block_2[0:image_array.shape[0],0:image_array.shape[1]]
   result2 = image2_array[:,:, 0] / 255 * block_2
   
   rst = (result + result2).astype(np.uint8)
   return rst

if __name__ == "__main__":
    args = parser.parse_args()

    mask_up = cv2.imread(args.up)
    mask_bot = cv2.imread(args.bot)

   #  for bot mask with unrelated objects, do:
   #  mask = cv2.imread("guide_mask_bot_full.png")
   #  mask_in = cv2.imread("guide_mask_in.png")
   #  mask_out = mask - mask_in
   #  cv2.imwrite("guide_mask_bot.png", mask_out)

    mask_up_ds = cv2.resize(mask_up, (80, 60))
    mask_bot_ds = cv2.resize(mask_bot, (80, 60))
    
    guide = generate_guide_on_mask(mask_up_ds, mask_bot_ds)
    cv2.imwrite(args.guide, guide)