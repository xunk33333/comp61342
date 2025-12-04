import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """Simple CNN model for iCubWorld28 classification"""
    
    def __init__(self, config):
        """
        Initialize CNN model
        
        Args:
            config: Configuration dictionary containing model parameters
        """
        super(SimpleCNN, self).__init__()
        
        # Get parameters from configuration
        input_channels = config['model']['input_channels']
        input_size = config['model']['input_size']
        num_classes = config['model']['num_classes']
        conv_channels = config['model']['conv_channels']
        fc_sizes = config['model']['fc_sizes']
        dropout_rate = config['model']['dropout_rate']
        use_batch_norm = config['model']['use_batch_norm']
        
        # Convolutional layers
        self.conv_layers = nn.ModuleList()
        in_channels = input_channels
        
        for i, out_channels in enumerate(conv_channels):
            conv_layer = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
            self.conv_layers.append(conv_layer)
            
            if use_batch_norm:
                self.conv_layers.append(nn.BatchNorm2d(out_channels))
            
            self.conv_layers.append(nn.ReLU(inplace=True))
            self.conv_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            
            in_channels = out_channels
        
        # Calculate convolutional layer output size
        self.conv_output_size = input_size // (2 ** len(conv_channels))
        conv_output_channels = conv_channels[-1]
        fc_input_size = conv_output_channels * self.conv_output_size * self.conv_output_size
        
        # Fully connected layers
        self.fc_layers = nn.ModuleList()
        in_features = fc_input_size
        
        for i, out_features in enumerate(fc_sizes):
            self.fc_layers.append(nn.Linear(in_features, out_features))
            self.fc_layers.append(nn.ReLU(inplace=True))
            self.fc_layers.append(nn.Dropout(dropout_rate))
            in_features = out_features
        
        # Output layer
        self.output_layer = nn.Linear(in_features, num_classes)
        
        # Save configuration
        self.config = config
        
        print(f"Model initialized with:")
        print(f"  Input size: {input_size}x{input_size}x{input_channels}")
        print(f"  Conv channels: {conv_channels}")
        print(f"  FC sizes: {fc_sizes}")
        print(f"  Num classes: {num_classes}")
        print(f"  Dropout rate: {dropout_rate}")
    
    def forward(self, x):
        """Forward propagation"""
        # Convolutional layers
        for layer in self.conv_layers:
            x = layer(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        for layer in self.fc_layers:
            x = layer(x)
        
        # Output layer
        x = self.output_layer(x)
        
        return x
    
    def get_feature_maps(self, x):
        """Get feature maps (for visualization)"""
        feature_maps = []
        
        # Convolutional layers
        for layer in self.conv_layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                feature_maps.append(x.detach())
        
        return feature_maps


class AdvancedCNN(nn.Module):
    """More advanced CNN model with residual connections"""
    
    def __init__(self, config):
        super(AdvancedCNN, self).__init__()
        
        input_channels = config['model']['input_channels']
        num_classes = config['model']['num_classes']
        
        # First convolutional block
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Second convolutional block
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Third convolutional block
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def create_model(config, model_type='simple'):
    """Create model instance"""
    if model_type == 'simple':
        return SimpleCNN(config)
    elif model_type == 'advanced':
        return AdvancedCNN(config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model):
    """Calculate number of model parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test model
    import yaml
    
    # Load configuration
    with open('config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Create simple model
    print("Testing SimpleCNN...")
    simple_model = create_model(config, 'simple')
    print(f"Number of parameters: {count_parameters(simple_model):,}")
    
    # Test forward propagation
    test_input = torch.randn(4, 3, 128, 128)  # Batch size=4, channels=3, size=128x128
    output = simple_model(test_input)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Create advanced model
    print("\nTesting AdvancedCNN...")
    advanced_model = create_model(config, 'advanced')
    print(f"Number of parameters: {count_parameters(advanced_model):,}")
    
    output = advanced_model(test_input)
    print(f"Output shape: {output.shape}")
