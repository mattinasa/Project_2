import pandas as pd


class ICDataAnalyzer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

    def load_data(self):
            # 尝试读取数据，读取成功返回DataFrame，失败返回None
        try:
            print(f"正在读取文件: {self.file_path}")

            # 读取数据（制表符分隔）
            self.df = pd.read_csv(self.file_path, sep='\t', encoding='utf-8')

            print(f"成功读取 {len(self.df)} 行数据，共 {len(self.df.columns)} 列")

            return self.df

        except FileNotFoundError:
            print(f"错误：文件不存在 {self.file_path}")
            return None
        except Exception as e:
            print(f"读取文件失败: {e}")
            return None

