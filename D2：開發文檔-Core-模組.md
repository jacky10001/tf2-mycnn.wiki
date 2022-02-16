## Feature

- 基於 `tf.keras.Model` 的實例 (instance)，建立核心模型類別 `KerasModel`。  
  ****不採用**** Subclassing Model 的繼承機制來訪問 `tf.keras.Model` 原有屬性/方法。
- 將常見的 Keras 用法寫進 `KerasModel` 類別方法中，只需要設定部分參數即可。
- 藉由繼承 `KerasModel` 來實現各種 CNN Model，同時允許使用 `tf.keras.Model` 原有方法。  
  (必須是未被 `KerasModel` 覆蓋的原方法。如: `compile()`、`fit()`、`evaluate()`、`predict()` . . . 等等。)

## 關於 KerasModel 核心類別

`KerasModel` 中的方法，只是將我自己常用的功能包裝起來，例如：

- 常用參數設定
- 每個檢查點權重保存
- 最佳權重保存
- 訓練過程曲線
- 存/畫出模型結構
- 模型效能評估

> 有些功能是我在 `Keras 1 (Theano)` 、 `Keras 2 (TensorFlow)` 所使用，這邊程式其實是基於當時的類別重新編寫  
> 現在更新到了 `tf.keras`，已經補充很多我當時需要自己寫的功能，也有更多 API 可以運用，減少 `core` 程式量 (~~可說是幾乎沒啥要做了www~~)  

## Example

### 引入 Keras Layer API

```python
from tensorflow.keras import layers
```

### 引入 KerasModel 的方式

```python
# 模型檔案放置在 mycnn 內部的呼叫方式
from .core import KerasModel

# 模型檔案放置外部的呼叫方式
from mycnn.core import KerasModel
```

### 建構模型類別

- 可以利用 `__init__()` 編寫自己的輸入參數，但是輸入參數一定要包含 `**kwargs`，最後呼叫 `super().__init__(**kwargs)`
- 覆寫 `build()` 來建構神經網路模型，最後一定要用 `setup_model()` 回傳神經網路的輸入及輸出。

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