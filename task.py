import pandas as pd


class ICDataAnalyzer:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None

    def load_data(self):# 尝试读取数据，读取成功返回DataFrame，失败返回None
        try:
            print(f"正在读取文件: {self.file_path}")
            self.df = pd.read_csv(self.file_path, sep='\t', encoding='utf-8')# 读取数据（制表符分隔）
            print(f"成功读取 {len(self.df)} 行数据，共 {len(self.df.columns)} 列")
            return self.df

        except FileNotFoundError:
            print(f"错误：文件不存在 {self.file_path}")
            return None
        except Exception as e:
            print(f"读取文件失败: {e}")
            return None

    def compute_station_count(self):#计算搭乘站点数（上车站点与下车站点的绝对差值）
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        self.df['搭乘站点数'] = abs(self.df['上车站点'] - self.df['下车站点']) #计算绝对差值
        return self.df['搭乘站点数']

    def get_basic_info(self):#获取数据集的基本信息
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        info = {
            '行数': len(self.df),
            '列数': len(self.df.columns),
            '各列数据类型': self.df.dtypes
        }
        return info

    def print_head(self, n=5):#打印前五行

        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return

        print("\n" + "=" * 60)
        print(f"数据集前{n}行：")
        print("=" * 60)
        print(self.df.head(n))

    def print_basic_info(self):#打印基本信息
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return

        info = self.get_basic_info()
        print("\n" + "=" * 60)
        print("数据集基本信息：")
        print("=" * 60)
        print(f"行数: {info['行数']}")
        print(f"列数: {info['列数']}")
        print("\n各列数据类型：")
        print(info['各列数据类型'])

    def parse_time(self):  # 用于时间转化与解析
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        try:
            self.df['交易时间_datetime'] = pd.to_datetime(self.df['交易时间'])  # 转换为datetime类型
            self.df['hour'] = self.df['交易时间_datetime'].dt.hour  # 提取小时字段
            return self.df['hour']

        except Exception as e:
            print(f"时间解析失败: {e}")
            return None

    def run_analysis(self):
        if self.load_data() is None:#加载数据
            return None

        self.compute_station_count()#计算站数
        self.print_head()#运行打印前五行
        self.print_basic_info()#打印基本信息
        self.parse_time()
        return self.df




if __name__ == "__main__":
    analyzer = ICDataAnalyzer('ICData.csv')
    df = analyzer.run_analysis()#任务1.1的完整分析
