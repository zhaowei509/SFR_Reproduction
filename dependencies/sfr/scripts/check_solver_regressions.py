from src.tools.callback import LossCallback
class QuietLoss(LossCallback):
    def on_train_begin(self):
        pass
    def on_train_end(self):
        pass
