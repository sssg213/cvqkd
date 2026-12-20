import os
import scipy.io as sio


class FileHandler:
    def __init__(self, directory):
        """
        初始化类，设置工作目录
        :param directory: 文件夹路径
        """
        self.directory = directory
        if not os.path.exists(self.directory):
            os.makedirs(self.directory)

    def save_mat_file(self, filename, data):
        """
        保存数据为 .mat 文件
        :param filename: 文件名
        :param data: 要保存的字典格式数据
        """
        if not filename.endswith('.mat'):
            filename += '.mat'
        filepath = os.path.join(self.directory, filename)
        sio.savemat(filepath, data)
        print(f"文件已保存: {filepath}")

    def load_mat_file(self, filename):
        """
        加载指定的 .mat 文件
        :param filename: 文件名
        :return: 加载的 .mat 文件中的数据
        """
        if not filename.endswith('.mat'):
            filename += '.mat'
        filepath = os.path.join(self.directory, filename)

        if os.path.exists(filepath):
            data = sio.loadmat(filepath)
            print(f"文件已加载: {filepath}")
            return data
        else:
            print(f"文件不存在: {filepath}")
            return None

    def list_mat_files(self):
        """
        列出目录中所有的 .mat 文件
        :return: .mat 文件名列表
        """
        files = [f for f in os.listdir(self.directory) if f.endswith('.mat')]

    def save_txt_file(self, filename, data):
        """
        保存内容为 .txt 文件
        :param filename: 文件名
        :param content: 要保存的内容，字符串格式
        """
        if not filename.endswith('.txt'):
            filename += '.txt'
        filepath = os.path.join(self.directory, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(data)
        print(f"文本文件已保存: {filepath}")

