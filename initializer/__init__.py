from .initializer import initialize_layers

"""

# 假设已有 model
model = MyModel()

# 默认跳过
model = initialize_layers(model, enable=False)

# 开启交互模式
model = initialize_layers(model, enable=True, json_path="layer_init_spec.json", log_dir="./init_logs")
"""