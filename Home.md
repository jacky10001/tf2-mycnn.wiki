# tf2-mycnn Wiki 主頁

基於 Keras 實現常見的一些經典 CNN，這裡將會紀錄一些開發過程中的筆記。  
這邊也會記錄一些與實作無關的知識，畢竟這些吃飯傢伙久了還是會忘記XD  

有些內容可能出自其他網站，我會標明出處，若有疑慮再煩請 issue 告知我，感謝

## 目前可訓練的範例

-: 表示 **程式尚未執行**  
x: 表示 **程式尚未準備**  

### 分類 (Classification)

|架構名稱|資料|優化器|損失函數|效能(Accuracy)|
|:-:|:-:|:-:|:-:|:-:|
|[LeNet5](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/lenet.py#L8-L43)|MNIST|SGD|Cross-Entropy|98.65%|
|[AlexNet](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/alexnet.py#L245-L313)|CatsVsDogs|SGD|Cross-Entropy|85.31%|
|[VGG16](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/vgg.py#L177-L242)|CatsVsDogs|SGD|Cross-Entropy|86.77%|
|[GoogLeNet](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/googlenet.py#L71-L132)|CatsVsDogs|SGD|Cross-Entropy|94.31%|
|[ResNet50](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/resnet.py#L102-L159)|CatsVsDogs|Adam|Cross-Entropy|94.02%|

> 目前結果都是從頭訓練神經網路，所以訓練的超參數都還沒調整，  
> 現階段是用 MNIST、貓狗這兩個資料集驗證程式是否可以正常運作。
### 分割 (Segmentation)

|架構名稱|資料|效能(準確度)|
|:-:|:-:|:-:|
|[FCN](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/fcn.py)|VOC2012|x|