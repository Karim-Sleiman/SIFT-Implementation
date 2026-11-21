'''
input data from database folder
'''
import os
import numpy as np
import skimage as ski

from utils.paths import get_name_from_path
from processing.preprocessing import preprocess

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

class reader:
    def __init__(self, path):
        self.path = path
        self.item_list = isinstance(path, list)

    def load_from_path(self, raw_path):
        return ski.io.imread(raw_path)

class Dataloader:
    def __init__(self, path_data, preprocess:bool = True):
        self.path_data = path_data
        self.main_set = MainSet(path_data)
        self.preprocess = preprocess

    def all_items(self):
        return self.main_set.load_paths()

    def get_item(self, index:int):
        if index >= len(self.all_items()):
            raise(IndexError("The given index is out of range."))
        current_image_path = os.path.join(self.path_data, self.all_items()[index])
        current_image = reader(current_image_path).load_from_path(current_image_path)
        if self.preprocess:
            gray_image = preprocess(current_image).gray_scale()
            normalized_image = preprocess(gray_image).normalize()
            camera_blurred_image = preprocess(normalized_image).camera_blur()
            return preprocess(camera_blurred_image).double_size()
        else:
            return current_image

    

    