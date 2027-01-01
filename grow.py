"""Give the brain more neurons.  python grow.py [first_layer] [second_layer]"""
import shutil, sys
from agents import NeuralAI

a = int(sys.argv[1]) if len(sys.argv) > 1 else 128
b = int(sys.argv[2]) if len(sys.argv) > 2 else 32
shutil.copy("brain.npz", "brain_before_growing.npz")   # fails if there is no brain
net = NeuralAI()
net.grow(a, b)
net.save()
print(f"Brain now has {net.p[1].size} + {net.p[3].size} hidden neurons.")
