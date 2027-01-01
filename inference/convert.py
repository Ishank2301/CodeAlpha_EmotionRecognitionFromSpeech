import numpy as np, tensorflow as tf, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.model_loader import AttentionLayer
m = tf.keras.models.load_model(Path(sys.argv[1]), custom_objects={"AttentionLayer": AttentionLayer}, compile=False)
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
@tf.function(input_signature=[tf.TensorSpec([1,130,262],tf.float32)])
def predict(x):return m(x,training=False)
f=convert_variables_to_constants_v2(predict.get_concrete_function(),lower_control_flow=False)
converter=tf.lite.TFLiteConverter.from_concrete_functions([f])
lite=converter.convert()
print('Flatbuffer bytes',len(lite))
i=tf.lite.Interpreter(model_content=lite,num_threads=1)
i.allocate_tensors()
rng=np.random.default_rng(0)
from parity import fixtures
from itertools import chain

random_inputs = (rng.normal(size=[1,130,262]).astype('float32') for _ in range(3))
for x in chain(random_inputs, fixtures(np.zeros(262), np.ones(262))):
 y=m(x,training=False).numpy()
 i.set_tensor(i.get_input_details()[0]['index'],x)
 i.invoke()
 z=i.get_tensor(i.get_output_details()[0]['index'])
 print('Max error',np.abs(y-z).max(),np.argmax(y),np.argmax(z),flush=True)
 np.testing.assert_allclose(y, z, atol=1e-4, rtol=0)
 assert np.argmax(y) == np.argmax(z)
Path(sys.argv[2]).write_bytes(lite)
