'''
input data from database folder
'''
import os
import numpy as np
import skimage as ski

from utils.paths import get_name_from_path

class MainSet:
    def __init__(self, path):
        self.path = path

    def load_paths(self):
        return os.listdir(self.path)

    def get_random_image_path(self):
        rng = np.random.default_rng()
        return os.path.join(self.path,rng.choice(np.array(self.load_paths())))

    def get_path_by_name(self, name:str):
        count = 0
        for item in self.load_paths():
            true_item = get_name_from_path(item)
            if true_item == name:
                count+=1
                item_found = item
            else:
                continue
        if count!=1:
            raise(LookupError("The given name either was not found, or was found many times, either way, change the name."))
        return item_found

class preprocess:
    def __init__(self, path):
        self.path = path
        self.item_list = isinstance(path, list)

    def load_from_path(self, raw_path):
        return ski.io.imread(raw_path)

    def insure_gray(self, raw_path):
        image = self.load_from_path(raw_path)
        if image.ndim == 3:
            return ski.color.rgb2gray(image)
        return image

    def gray_scale(self):
        if self.item_list:
            return [self.insure_gray(path) for path in self.path]
        return self.insure_gray(self.path)