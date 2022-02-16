# LeNet5

目前在機器視覺應用中，就屬深度學習 (Deep Learning) 的機器學習演算法表現最好，主要是由一系列卷積運算來分析影像的神經網路，稱為卷積神經網路 (Convolutional Neural Network，CNN)。而在 CNN 中，LetNet5 可以說是最經典也最重要的架構，現在許多 CNN 的技術，可以說是從此延伸出來的，在許多書籍、教學中，都是利用這個模型來當作學習 CNN 的最初範例。

LeNet5 是 LeCun Yann 在 1990 ~ 1998 年代提出，作者認為影像裡的局部區域之間的像素應該具有高度相關性，因此直接使用像素作為神經網路的輸入反而不利於辨識，會失去像素與像素之間的關聯性，因此使用卷積運算來計算影像的局部特徵後，才把資訊輸入到神經網路中，而這樣的概念也成為最早 CNN 的基礎。

## 架構圖

![LeNet5](https://github.com/jacky10001/tf2-mycnn/blob/main/wiki/images/b1_lenet5.png)

## [程式碼實現](https://github.com/jacky10001/tf2-mycnn/blob/main/mycnn/lenet.py#L8-L43)

- 使用卷積運算來學習影像特徵
- 利用池化層來壓縮特徵資訊
- 特徵圖作為全連接層 (或稱分類器) 的輸入，進行影像分類

```python
class LeNet5(KerasModel):
    def __init__(self,
                 input_shape=(32, 32, 1),
                 classes_num=10,
                 **kwargs):
        self.input_shape = input_shape
        self.classes_num = classes_num
        super().__init__(**kwargs)
    
    def build(self):
        x_in = layers.Input(shape=self.input_shape)

        x = layers.Conv2D(
            filters=6,
            kernel_size=(5, 5),
            strides=(1, 1),
            padding='valid',
            activation='tanh'
        )(x_in)
        x = layers.AveragePooling2D((2,2))(x)

        x = layers.Conv2D(
            filters=16,
            kernel_size=(5, 5),
            strides=(1, 1),
            padding='valid',
            activation='tanh')(x)
        x = layers.AveragePooling2D((2,2))(x)

        x = layers.Flatten()(x)

        x = layers.Dense(120, activation='tanh')(x)
        x = layers.Dense(84, activation='tanh')(x)
        x_out = layers.Dense(self.classes_num, activation='softmax')(x)
        
        self.setup_model(x_in, x_out, name="LeNet5")
```

## Reference

[1] LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). [Gradient-based learning applied to document recognition.](http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf) Proceedings of the IEEE, 86(11), 2278-2324.