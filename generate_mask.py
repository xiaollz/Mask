###
# Mask generation python file.
###
import argparse

import cv2
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument('--image', default='chair_org.jpg', type=str,
                    help='The filename of image to be completed.')
parser.add_argument('--mask', default='mask.jpg', type=str,
                    help='Where to save the generated mask.')
parser.add_argument('--shape', default='circle', type=str,
                    help='Mask shape, circle or rect for rectangle.')                    
parser.add_argument('--size', default=10, type=int,
                    help='Size of mask.')


def erase_img(img):
    drawing = False # true if mouse is pressed
    ix,iy = -1,-1
    color = (255,255,255)
    size = args.size

    # mouse callback function
    def erase(event,x,y,flags,param):
        global ix,iy,drawing

        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                if args.shape == 'circle':
                   cv2.circle(img, (x, y), 10, (255, 255, 255), -1)
                   cv2.circle(mask, (x, y), 10, (255, 255, 255), -1)
                elif args.shape == 'rect':
                   cv2.rectangle(img,(x-size,y-size),(x+size,y+size),color,-1)
                   cv2.rectangle(mask,(x-size,y-size),(x+size,y+size),color,-1)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            if args.shape == 'circle':
               cv2.circle(img, (x, y), 10, (255, 255, 255), -1)
               cv2.circle(mask, (x, y), 10, (255, 255, 255), -1)
            elif args.shape == 'rect':
               cv2.rectangle(img,(x-size,y-size),(x+size,y+size),color,-1)
               cv2.rectangle(mask,(x-size,y-size),(x+size,y+size),color,-1)


    cv2.namedWindow('image')
    cv2.setMouseCallback('image',erase)
    mask = np.zeros(img.shape)
    

    while(1):
        img_show = img
        cv2.imshow('image',img_show)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break;

    #fill mask region to 1
    img = (img * (1-mask)) + mask

    cv2.destroyAllWindows()
    return img, mask

if __name__ == "__main__":
    args = parser.parse_args()

    image = cv2.imread(args.image)

    # generate mask by drawing
    image, mask = erase_img(image)
    cv2.imwrite(args.mask, mask)

    print('Shape of image: {}'.format(image.shape))
    print("Done.")
