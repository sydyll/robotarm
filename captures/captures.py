import cv2  #提高图像处理与视觉功能，属于一个模块
import time  #提供与时间相关的函数，生成基于时间的的字符串
import os  #提高操作系统交互的相关功能，比如文件和目录操作


save_dir=os.path.join("data","camera")  #定义一个拼接字符串，作为保存所有图片的文件夹名称，以及路径结构
os.makedirs(save_dir,exist_ok=True)   #根据路径名称，实际上创建一个目录   后面参数表示如果目录已存在，不会返回错误


#打开摄像头
cap=cv2.VideoCapture(0)   #创建一个videocapture对象，用于从摄像头中捕获视频流    参数0代表了默认的摄像头索引

if not cap.isOpened():   #videocapture对象的一个检测自身存在的方法，返回一个布尔值  如果摄像头打开并成功获取帧，则返回一个布尔值
    print("无法打开摄像头")
    exit()   #退出整个程序，可以去联想一下try catch程序崩溃


print("摄像头已打开，按空格拍照，按q退出")

img_count=0  #变量设置用于记录程序运行期间成功保存的图片

while True:
    ret,frame=cap.read()  #从摄像头中读取一帧图像    这个方法返回两个值，一个是布尔值表示是否读取到帧成功，一个是numpy数组，代表的是图像的本质数据
    if not ret:
        print("读取失败")
        break  #退出无限循环     优雅负责任的退出
    cv2.imshow("Press SPACE to capture ,q to quit",frame)   #frame是要显示的图像数据
    
    
    key=cv2.waitKey(1)  #等待毫米级数别的键盘输入  若1毫秒内有键盘按下，则返回按键的ascii数值，没有按下则返回-1，参数1意味着非常非常短暂，形成一种实时视频帧
    
    
    #空格保存图像         其实这个板块逻辑就是一旦打开就是一直是以图片帧形式流动，但我们要去抓取我们需要的帧
    if key ==32:  #空格键 
        timestamp=time.strftime("%Y%m%d_%H%M%S")      #生成一个指定格式的字符串   单个字母是格式代码，以%和格式代码组成占位符
        #Y代表年份  m代表两位数的月份   d代表两位数的日期  h代表两位数的24小时制  M代表分钟，S代表秒
        filename=os.path.join(save_dir,f"banana_{timestamp}.jpg")  #构建照片文件的完整路径和名称
        cv2.imwrite(filename,frame)   #将当前帧保存为图像文件
  

#字符串格式化，就是将固定的文本和可变的数据组合起来形成一个动态字符串。  字符串字面量是你直接写下来的字符串。  本质是需要一个模板字符串和占位符来实现格式化
        
        print(f"图像已经保存为{filename}")
        img_count+=1
    elif key==ord('q'):   #ord函数返回字符的ASCII值
        break
    
cap.release()   #释放摄像头资源
cv2.destroyAllWindows()  #关闭所有由imshow展示的窗口
print(f"共保存{img_count}张图像")

    

#程序思考一：有很多print语句，显示出调试的必要性，一方面可以反应出错误，运行状态，   一方面是利于交互，清晰展示设备状态


#程序思考二：一切围绕目标：将摄像头打开并拍照保存   逐步实现，先开摄像头  读取帧   显示画面  按键交互  然后是保存图像      


#程序思考三：   异常处理的必要性，对每一步可能出现的潜在错误情况的预判


#项目模块化思想：初始化模块   主处理模块   交互模块   数据保存   清理模块  


