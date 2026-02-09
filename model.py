from torch import nn

class CNN(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 2, dropout_rate: float = 0.0) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),    
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model(in_channels : int =3, num_classes : int =2, dropout_rate: float = 0.0) -> nn.Module:
    """
    Builds and returns a CNN model instance.
    Args:
        in_channels (int): Number of input channels (default is 3 for RGB images).
        num_classes (int): Number of output classes for classification.
        dropout_rate (float): Dropout rate for regularization (default is 0.0).
    Returns:
        nn.Module: A CNN model instance.
    """
    model = CNN(in_channels=in_channels, num_classes=num_classes, dropout_rate=dropout_rate)
    return model
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience       # số epoch cho phép không cải thiện
        self.min_delta = min_delta     # mức cải thiện tối thiểu
        self.best_loss = float('inf')
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss):
        # Nếu val_loss tốt hơn (giảm xuống)
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0  # reset counter
        else:
            # không cải thiện
            self.counter += 1

        # Nếu counter vượt patience → STOP
        if self.counter >= self.patience:
            self.should_stop = True


