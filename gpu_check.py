
import tensorflow as tf

print("TensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected!")
    for gpu in gpus:
        print(gpu)
else:
    print("No TensorFlow GPU detected.")
    print("We need to configure the GPU environment.")
