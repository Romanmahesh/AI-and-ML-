# import cv2 as cv
# #reading images
# img=cv.imread(r"facedetaction_project\img\1.png")
# #show image
# # [ cv.imshow("image",img) ] --
# #grayscaling the image or changing to any color you want
# # gray=cv.cvtColor(img,cv.COLOR_BGR2RGBA)
# #resize
# resized=cv.resize(img,(1000,1000))

# #rectange:(top left and top right corrdiaate)
#  #200 200 is x1y1 400 400 is x2y2 and next is color for ravtange and 4 is width of rectange
# cv.rectangle(resized,(200,200),(400,400),(0,255,0),6) 

# #Edge detcation using canny;canny is the pretrained ML model to detact edge
# #canny
# # edges=cv.Canny(resized,threshold1=500,threshold2=600)#to find 
# # flipped=cv.flip(resized,-1) #1 -1 value for  horizentaly or vertically flipping the 

# cv.imshow("image",resized)  
# #time to wait the 
# cv.waitKey(0) 

import cv2 as cv
#read the image
image = cv.imread(r"facedetaction_project\img\d.png")
#convert
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

#haar cascade 
face_cascade=cv.CascadeClassifier(cv.data.haarcascades+ "haarcascade_frontalface_default.xml")  #loading trained model
#scale factor:zoom by how much rate(and check face detaction) 1.1 is 10 percentege 1.2 is
# 20 and goes on and the less scale the more accurate
# #minNeighbour:5= if 5 rectange overlap in face the face is dectected and maximum area coverved area is collected 

faces=face_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5) #its return tuples ((x,y,w,h))
for (x,y,w,h) in faces:
    cv.rectangle(image,(x,y),(x+w,y+h),(0,255,0),3)
    
cv.imshow("faces",image)
cv.waitKey(0)



