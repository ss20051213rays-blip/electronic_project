import torch
import torch.nn.utils.prune as prune
from model import BallTrackerNet
import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True, help='Path to the pruned checkpoint (e.g., model_best.pt)')
    parser.add_argument('--output', type=str, default='pruned_clean_model.pt', help='Output path for the clean weights')
    args = parser.parse_args()

    model = BallTrackerNet()
    
    # Apply pruning masks so the state_dict keys match the saved checkpoint
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            if 'conv1.' not in name and 'conv18.' not in name:
                prune.l1_unstructured(module, name='weight', amount=0.0) # Dummy amount just to create weight_orig and weight_mask

    print(f"Loading pruned checkpoint: {args.weights}")
    model.load_state_dict(torch.load(args.weights, map_location='cpu'))

    print("Removing pruning hooks to bake in the zeros permanently...")
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            if 'conv1.' not in name and 'conv18.' not in name:
                prune.remove(module, 'weight')

    torch.save(model.state_dict(), args.output)
    print(f"Success! Clean pruned model saved to {args.output}. You can now deploy this.")

