'''
Loads the images of the database folder.
'''
import os

import skimage as ski

from processing.preprocessing import preprocess


class Dataloader:
    def __init__(self, path_data, preprocessed: bool = True):
        self.path_data = path_data
        self.preprocessed = preprocessed

    def all_items(self):
        '''Sorted file names in the database folder.'''
        return sorted(os.listdir(self.path_data))

    def get_item(self, index: int):
        '''Grayscale image in [0, 1] (raw if preprocessed is False); never doubled here.'''
        items = self.all_items()
        if index >= len(items):
            raise IndexError("The given index is out of range.")
        if index < 0:
            raise IndexError("The given index is negative.")
        image = ski.io.imread(os.path.join(self.path_data, items[index]))
        if not self.preprocessed:
            return image
        return preprocess(preprocess(image).normalize()).gray_scale()
