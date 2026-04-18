import pandas as pd
import numpy as np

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

    def compute_station_count(self):
        #计算搭乘站点数（|下车站点 - 上车站点|），新增为 ride_stops 列
        #若 ride_stops 为 0，视为异常记录，从数据集中删除
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        try:
            self.df['ride_stops'] = abs(self.df['上车站点'] - self.df['下车站点'])# 计算绝对差值
            # print(f"  ride_stops范围: {self.df['ride_stops'].min()} - {self.df['ride_stops'].max()}")##调试用
            abnormal_count = len(self.df[self.df['ride_stops'] == 0])# 统计异常记录（ride_stops == 0）

            if abnormal_count > 0:
                print(f"\n发现异常记录: {abnormal_count} 条 (ride_stops = 0)")
                before_count = len(self.df)# 删除异常记录
                self.df = self.df[self.df['ride_stops'] != 0]
                after_count = len(self.df)

                print(f"已删除 {before_count - after_count} 条异常记录")###用于报告数据处理进程
                print(f"剩余数据: {after_count} 条")
            else:
                print(f"\n无异常记录 (ride_stops = 0 的记录数为 0)")

            return self.df['ride_stops']

        except KeyError as e:
            print(f"错误：找不到列 {e}")
            print(f"当前列名: {list(self.df.columns)}")
            return None

    def check_missing_values(self, strategy='fill'):#缺失值检查与处理
        #处理策略，'fill' 填充 或 'drop' 删除，默认 'fill'
        if self.df is None:
            print("错误：数据未加载，请先调用 load_data()")
            return None

        missing_count = self.df.isnull().sum()# 统计各列缺失值
        missing_total = missing_count.sum()

        print(f"总缺失值数量: {missing_total}")
        print("\n各列缺失值详情:")
        for col in self.df.columns:
            count = missing_count[col]
            if count > 0:
                pct = (count / len(self.df)) * 100
                print(f"  {col}: {count} 条 ({pct:.2f}%)")
            else:
                print(f"  {col}: 0 条")

        if missing_total > 0:#如果有缺失值，执行处理策略
            print(f"\n【缺失值处理策略】")
            print(f"采用策略: {'填充' if strategy == 'fill' else '删除'}")

            if strategy == 'fill':#填充策略：数值列用中位数，非数值列用众数
                for col in self.df.columns:

                    if self.df[col].isnull().sum() > 0:
                        if self.df[col].dtype in ['int64', 'float64']:#数值列用中位数填充
                            median_val = self.df[col].median()
                            self.df[col].fillna(median_val, inplace=True)
                            print(f"  {col}: 用中位数 {median_val} 填充")

                        else:#非数值列用众数填充
                            mode_val = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else "未知"
                            self.df[col].fillna(mode_val, inplace=True)
                            print(f"  {col}: 用众数 '{mode_val}' 填充")

                print(f"\n填充后剩余缺失值: {self.df.isnull().sum().sum()}")

            elif strategy == 'drop':#删除策略：删除包含缺失值的行
                before_count = len(self.df)
                self.df.dropna(inplace=True)
                after_count = len(self.df)
                print(f"  删除了 {before_count - after_count} 行包含缺失值的数据")
                print(f"  剩余数据: {after_count} 行")
        else:
            print("\n✓ 数据无缺失值，无需处理")

        return missing_total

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

    def analyze_time_distribution(self):#时间分布分析
        if self.df is None:
            print("错误：数据未加载，请先执行任务一")
            return None

        if 'hour' not in self.df.columns:# 检查必要的列
            print("错误：缺少 'hour' 列，请先执行 parse_time()")
            return None

        hour_array = self.df['hour'].values
        card_type_array = self.df['刷卡类型'].values

        is_normal_card = (card_type_array == 0)# 筛选刷卡类型为0的记录
        normal_hours = hour_array[is_normal_card]

        early_peak_count = np.sum(normal_hours < 7)
        late_night_count = np.sum(normal_hours >= 22)
        total_count = len(normal_hours)

        early_peak_pct = (early_peak_count / total_count) * 100 if total_count > 0 else 0 # 计算百分比
        late_night_pct = (late_night_count / total_count) * 100 if total_count > 0 else 0

        # 打印结果
        print("\n" + "=" * 60)
        print("【任务二：时间分布分析 - 早晚时段刷卡量统计】")
        print("=" * 60)
        print(f"全天总刷卡量（刷卡类型=0）: {total_count:,} 条")
        print("\n使用 numpy 布尔索引统计结果：")
        print("-" * 40)
        print(f"早峰前时段 (hour < 7):")
        print(f"  刷卡量: {early_peak_count:,} 条")
        print(f"  占比: {early_peak_pct:.2f}%")
        print(f"\n深夜时段 (hour >= 22):")
        print(f"  刷卡量: {late_night_count:,} 条")
        print(f"  占比: {late_night_pct:.2f}%")

        return {
            'early_peak_count': early_peak_count,
            'late_night_count': late_night_count,
            'total_count': total_count,
            'early_peak_pct': early_peak_pct,
            'late_night_pct': late_night_pct
        }

    def run_analysis(self):

        if self.load_data() is None:#加载数据
            return None
        ####任务1，数据预处理
        self.print_head()#打印前五行
        self.print_basic_info()#打印基本信息
        self.parse_time()#时间解析
        self.compute_station_count()#计算节点并处理异常数据
        self.check_missing_values(strategy='fill')#缺失值检查和处理，默认处理策略为填充数据，处理方式：数值取中位数，非数值取众数

        ####任务2：时间分布分析
        self.analyze_time_distribution()

        return self.df


if __name__ == "__main__":
    analyzer = ICDataAnalyzer('ICData.csv')
    df = analyzer.run_analysis()#任务1.1的完整分析
