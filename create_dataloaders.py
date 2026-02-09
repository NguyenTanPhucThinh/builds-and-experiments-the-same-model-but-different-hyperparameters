from torchvision import datasets, transforms
from torch.utils.data import DataLoader
def get_dataloaders_A(train_dir : str
                      ,val_dir  : str, 
                      test_dir : str,
                      batch_size: int = 32, 
                      num_workers: int = 0):
    """
    Args: 
        train_dir (str): Directory path for training data.
        test_dir (str): Directory path for testing data.
        transform_1 (torchvision.transforms): Transformations for training data.
        transform_2 (torchvision.transforms): Transformations for testing data.
        batch_size (int): Number of samples per batch.
        num_workers (int): Number of subprocesses to use for data loading.
    Returns:
        train_dataloader (DataLoader): DataLoader for training data.    
        test_dataloader (DataLoader): DataLoader for testing data.
        class_names (list): List of class names.        
    """
    transform1 = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    transform2 = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    transforms3 = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    train_data = datasets.ImageFolder(root=train_dir, transform=transform1)
    val_data = datasets.ImageFolder(root=val_dir, transform=transform2)
    test_data = datasets.ImageFolder(root=test_dir, transform=transforms3)

    class_names = train_data.classes

    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_dataloader, val_dataloader, test_dataloader, class_names

def get_dataloaders_B(train_dir : str
                      ,val_dir  : str, 
                      test_dir : str,
                      batch_size: int = 32, 
                      num_workers: int = 0):
    """
    Args: 
        train_dir (str): Directory path for training data.
        test_dir (str): Directory path for testing data.
        transform_1 (torchvision.transforms): Transformations for training data.
        transform_2 (torchvision.transforms): Transformations for testing data.
        batch_size (int): Number of samples per batch.
        num_workers (int): Number of subprocesses to use for data loading.
    Returns:
        train_dataloader (DataLoader): DataLoader for training data.    
        test_dataloader (DataLoader): DataLoader for testing data.
        class_names (list): List of class names.        
    """
    transform1 = transforms.Compose([
    transforms.RandomResizedCrop(64, scale=(0.9, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5),             
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02), 
    transforms.ToTensor(),              
   ])
    transform2 = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    transforms3 = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
    ])
    train_data = datasets.ImageFolder(root=train_dir, transform=transform1)
    val_data = datasets.ImageFolder(root=val_dir, transform=transform2)
    test_data = datasets.ImageFolder(root=test_dir, transform=transforms3)
    
    class_names = train_data.classes
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_dataloader, val_dataloader, test_dataloader, class_names
