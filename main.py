import cv2

def face_detection():
    # 加载人脸级联分类器（使用OpenCV内置路径）
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        print("错误：人脸级联分类器加载失败，请检查OpenCV安装")
        return

    # 打开默认摄像头（0为默认，多个摄像头可尝试1、2等）
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return

    while True:
        # 读取摄像头画面
        ret, frame = cap.read()
        if not ret:
            print("提示：摄像头画面读取失败，程序即将退出")
            break

        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 检测人脸
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        # 绘制人脸框
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # 显示画面
        cv2.imshow('Face Detection', frame)

        # 按'q'键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    face_detection()