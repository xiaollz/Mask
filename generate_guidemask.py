###
# Guide generation python file.
###
import argparse
import cv2
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument('--image', default='test_1.png', type=str,
                    help='The filename of image to be completed.')       


# mouse operatation
lsPointsChoose = []
tpPointsChoose = []
pointsCount = 0
count = 0
pointsMax = 6  # max point number

def on_mouse(event, x, y, flags, param):
    global img, point1, point2, count, pointsMax
    global lsPointsChoose, tpPointsChoose
    global pointsCount
    global img2, ROI_bymouse_flag
    img2 = img.copy() 
 
    if event == cv2.EVENT_LBUTTONDOWN:
        pointsCount = pointsCount + 1
        point1 = (x, y)
        print("current point:")
        print (x, y)

        cv2.circle(img2, point1, 10, (0, 255, 0), 1)
 
        lsPointsChoose.append([x, y])  
        tpPointsChoose.append((x, y)) 
        # ----------------------------------------------------------------------
        print('pointsCount:', pointsCount)
        print(tpPointsChoose)
        for i in range(len(tpPointsChoose) - 1):
            cv2.line(img2, tpPointsChoose[i], tpPointsChoose[i + 1], (0, 0, 255), 1)
        # ----------------------------------------------------------------------
        if (pointsCount == pointsMax):
            ROI_byMouse()
            ROI_bymouse_flag = 1
            lsPointsChoose = []
 
        cv2.imshow('src', img2)
    # -------------------------右键按下清除轨迹-----------------------------
    if event == cv2.EVENT_RBUTTONDOWN:
        print("right-mouse")
        pointsCount = 0
        tpPointsChoose = []
        lsPointsChoose = []
        #print(len(tpPointsChoose))
        for i in range(len(tpPointsChoose) - 1):
            cv2.line(img2, tpPointsChoose[i], tpPointsChoose[i + 1], (0, 0, 255), 2)
        cv2.imshow('src', img2)

    if event == cv2.EVENT_MOUSEMOVE:
        print(x, y)
 
def ROI_byMouse():
    global src, ROI, ROI_flag, mask2
    mask = np.zeros(img.shape, np.uint8)
    pts = np.array([lsPointsChoose], np.int32)
    pts = pts.reshape((-1, 1, 2))
 
    # polygon
    mask = cv2.polylines(mask, [pts], True, (255, 255, 255))
    # fill
    mask2 = cv2.fillPoly(mask, [pts], (255, 255, 255))
    cv2.imshow('mask', mask2)
    cv2.imwrite('guide_mask.png', mask2)
    ROI = cv2.bitwise_and(mask2, img)
    cv2.imwrite('ROI.png', ROI)
    cv2.imshow('ROI', ROI)

if __name__ == "__main__":
    args = parser.parse_args()

    img = cv2.imread(args.image)
    ROI = img.copy()
    cv2.namedWindow('src')
    cv2.setMouseCallback('src', on_mouse)
    cv2.imshow('src', img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    print("Step 1: generate mask Done.")

# # -----------------------fixed point ROI-------------------
# def fixed_ROI():
#     mask = np.zeros(img.shape, np.uint8)
#     pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32) 
#     pts = pts.reshape((-1, 1, 2))
#     mask = cv2.polylines(mask, [pts], True, (255, 255, 255))
#     mask2 = cv2.fillPoly(mask, [pts], (255, 255, 255))
#     cv2.imshow('mask', mask2)
#     # cv2.imwrite('mask.bmp', mask2)
#     # cv2.drawContours(mask,points,-1,(255,255,255),-1)
#     ROI = cv2.bitwise_and(mask2, img)
#     cv2.imshow('ROI', ROI)
#     # cv2.imwrite('ROI.bmp', ROI)