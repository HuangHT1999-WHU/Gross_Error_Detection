import numpy as np
import math
from collections import defaultdict
import os
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# 定义常量
METHOD_ID = 1                       # 默认使用1:Lpvs（2:LD3  3:LD2  4:LOH）
REGULARIZATION_EPS = 1e-6           # 矩阵正则化参数
M0 = 2.8e-3                         # 像点坐标量测中误差：2.8μm = 2.8e-3 mm
MIN_SIGMA = 4.0                     # 粗差最小误差倍数（4σ）
MAX_SIGMA = 100.0                   # 粗差最大误差倍数（100σ）
OUTLIER_WEIGHT_THRESHOLD = 0.1      # 误差点标记阈值（权值低于此值为误差点）
PROCESS_PAIRS = [(0, 1), (1, 2)]    # 固定处理的像对：(0,1)=1-2像对，(1,2)=2-3像对
IMAGE_COUNT = 3                     # 总影像数量（必须≥3）


class GCP:
    """地面控制点类"""

    def __init__(self, id=0, x=0, y=0, z=0, d=3):
        self.ID = id
        self.X = x
        self.Y = y
        self.Z = z
        self.demension = d

        # 内部类GCPpixel的实现
        class GCPpixel:
            def __init__(self):
                self.imgID = -1
                self.x = 0
                self.y = 0

        self.pixels = []

    def getID(self):
        return self.ID

    def getX(self):
        return self.X

    def getY(self):
        return self.Y

    def getZ(self):
        return self.Z

    def getDemension(self):
        return self.demension


class ImagePixel:
    """影像像素点类"""

    def __init__(self, id=-1, x=0, y=0):
        self.ID = id
        self.x = x
        self.y = y


class Inner:
    """内方位元素结构体"""

    def __init__(self):
        self.f = 0
        self.x0 = 0
        self.y0 = 0


class Exterior:
    """外方位元素结构体"""

    def __init__(self, Xs=0, Ys=0, Zs=0, phi=0, omega=0, kappa=0):
        self.Xs = Xs
        self.Ys = Ys
        self.Zs = Zs
        self.phi = phi
        self.omega = omega
        self.kappa = kappa


class Image:
    """影像类"""

    def __init__(self, ID=-1, inner=None, exterior=None, pixels=None):
        self.ID = ID
        self.in_ = Inner() if inner is None else inner
        self.ext = Exterior() if exterior is None else exterior
        self.pixels = defaultdict(ImagePixel) if pixels is None else pixels
        self.pixelNum = len(self.pixels)

    def setID(self, ID):
        self.ID = ID

    def setIOE(self, inner):
        self.in_ = inner

    def setEOE(self, exterior):
        self.ext = exterior

    def getPixelNum(self):
        return self.pixelNum

    def getID(self):
        return self.ID

    def getInner(self):
        return self.in_

    def getExt(self):
        return self.ext

    def __getitem__(self, id):
        return self.pixels[id]

    def getPixel(self, id):
        return self.pixels[id]

    def insert(self, pixel):
        self.pixels[pixel.ID] = pixel
        self.pixelNum = len(self.pixels)
        return 0

    def find(self, id):
        return id in self.pixels

    def __iter__(self):
        return iter(self.pixels.items())


class ErrorDetection:
    """误差检测主类"""

    def __init__(self):
        self.m0 = M0                    # 像点量测中误差：2.8μm = 2.8e-3 mm
        self.photographyScale = 25000   # 摄影比例尺 1:25000
        self.images = []                # 影像列表（支持存储3个影像）
        self.GCPs = []                  # 地面控制点
        self.all_pair_results = []      # 所有像对的检测结果：每个元素是dict，包含像对信息、粗差字典、统计信息

    def is_valid_image_id(self, s):
        """判断是否为有效的影像标识"""
        if not s.strip():
            return False
        # 去除负号后判断是否为纯数字
        return s.lstrip('-').isdigit()

    def get_common_pixel(self, img1, img2):
        """获取两个影像的公共像素点"""
        img1_pixels = img1.pixels
        img2_pixels = img2.pixels

        # 遍历较小的字典以提高效率
        common_pixels = []
        if len(img1_pixels) > len(img2_pixels):
            for pid in img2_pixels:
                if pid in img1_pixels:
                    common_pixels.append(pid)
        else:
            for pid in img1_pixels:
                if pid in img2_pixels:
                    common_pixels.append(pid)
        return common_pixels

    def safe_matrix_inversion(self, matrix):
        """安全的矩阵求逆，处理奇异矩阵问题"""
        try:
            # 添加正则化项，避免矩阵奇异
            reg_matrix = matrix + REGULARIZATION_EPS * np.eye(matrix.shape[0])
            return np.linalg.inv(reg_matrix)
        except np.linalg.LinAlgError:
            # 如果仍然奇异，使用伪逆
            print("警告：矩阵接近奇异，使用伪逆")
            return np.linalg.pinv(matrix)

    def process_single_pair(self, img1, img2, pair_name):
        """处理单个像对的粗差检测，仅返回4σ~100σ的粗差点信息和统计信息"""
        print(f"\n开始处理像对：{pair_name}（影像ID：{img1.getID()} - {img2.getID()}）")

        # 获取公共像素点
        cPixels = self.get_common_pixel(img1, img2)
        num_common = len(cPixels)
        print(f"像对{pair_name}：找到{num_common}个公共像素点")

        if num_common < 5:
            print(f"像对{pair_name}：公共像素点数量不足，无法进行相对定向")
            return None, None

        # 相对定向和误差检测（核心逻辑）
        f = img1.getInner().f
        phi, omega, kappa, u, v = 0.0, 0.0, 0.0, 0.0, 0.0

        # 初始化矩阵
        A = np.zeros((num_common, 5))
        DX = np.zeros((5, 1))
        P = np.eye(num_common)
        Q = np.zeros((num_common, 1))

        loop_num1 = 0
        errorPoints = set()  # 该像对的误差点集合（权值<0.1的点）

        # 开始选权迭代（标记误差点）
        while True:
            loop_num1 += 1
            loop_num2 = 0

            # 开始相对定向
            while True:
                loop_num2 += 1

                # 计算基线分量
                Bx = 1  # 设置Bx为1（相对定向中基线长度可任意设定）
                By = Bx * u
                Bz = Bx * v

                # 计算旋转矩阵元素（弧度制）
                cos_phi = math.cos(phi)
                sin_phi = math.sin(phi)
                cos_omega = math.cos(omega)
                sin_omega = math.sin(omega)
                cos_kappa = math.cos(kappa)
                sin_kappa = math.sin(kappa)

                a1 = cos_phi * cos_kappa - sin_phi * sin_omega * sin_kappa
                a2 = -cos_phi * sin_kappa - sin_phi * sin_omega * cos_kappa
                a3 = -sin_phi * cos_omega
                b1 = cos_omega * sin_kappa
                b2 = cos_omega * cos_kappa
                b3 = -sin_omega
                c1 = sin_phi * cos_kappa + cos_phi * sin_omega * sin_kappa
                c2 = -sin_phi * sin_kappa + cos_phi * sin_omega * cos_kappa
                c3 = cos_phi * cos_omega

                # 为每个点构建方程
                valid_points = 0
                for i in range(num_common):
                    try:
                        # 获取像素坐标
                        pid = cPixels[i]
                        pix1 = img1[pid]
                        pix2 = img2[pid]

                        X1 = pix1.x - img1.getInner().x0  # 考虑主点坐标
                        Y1 = pix1.y - img1.getInner().y0
                        Z1 = -f

                        x2 = pix2.x - img2.getInner().x0
                        y2 = pix2.y - img2.getInner().y0

                        # 计算像空间辅助坐标
                        X2 = a1 * x2 + a2 * y2 - a3 * f
                        Y2 = b1 * x2 + b2 * y2 - b3 * f
                        Z2 = c1 * x2 + c2 * y2 - c3 * f

                        # 计算点投影系数
                        denominator = X1 * Z2 - Z1 * X2
                        if abs(denominator) < 1e-10:
                            # 避免除零，标记为误差点
                            P[i, i] = 0
                            errorPoints.add(pid)
                            continue

                        N1 = (Bx * Z2 - Bz * X2) / denominator
                        N2 = (Bx * Z1 - Bz * X1) / denominator

                        # 构建矩阵A（相对定向方程系数）
                        A[i, 0] = -X2 * Y2 * N2 / Z2
                        A[i, 1] = -(Z2 + Y2 * Y2 / Z2) * N2
                        A[i, 2] = X2 * N2
                        A[i, 3] = Bx
                        A[i, 4] = -Y2 * Bx / Z2

                        # 构建常数项Q（误差方程右边）
                        Q[i, 0] = N1 * Y1 - N2 * Y2 - By

                        valid_points += 1

                    except Exception as e:
                        print(f"像对{pair_name}：构建方程时出错（点ID: {cPixels[i]}）: {e}")
                        P[i, i] = 0
                        errorPoints.add(cPixels[i])

                if valid_points < 5:
                    print(f"像对{pair_name}：有效点数不足，无法继续计算")
                    return None, None

                # 求解法方程（使用安全的矩阵求逆）
                A_T = A.T
                try:
                    ATPA = A_T @ P @ A
                    inv_ATPA = self.safe_matrix_inversion(ATPA)
                    DX = inv_ATPA @ A_T @ P @ Q
                except Exception as e:
                    print(f"像对{pair_name}：求解法方程失败: {e}")
                    return None, None

                # 更新参数
                phi += DX[0, 0]
                omega += DX[1, 0]
                kappa += DX[2, 0]
                u += DX[3, 0]
                v += DX[4, 0]

                # 检查收敛条件
                max_dx = np.max(np.abs(DX))
                if max_dx < 3e-5 or loop_num2 > 30:
                    break  # 内层循环终止

            # 计算残差和统计信息
            V = A @ DX - Q
            try:
                # 计算权矩阵的逆（处理零权情况）
                P_inv = np.zeros_like(P)
                for i in range(num_common):
                    if P[i, i] > 1e-10:
                        P_inv[i, i] = 1 / P[i, i]
                    else:
                        P_inv[i, i] = 0
            except Exception as e:
                print(f"像对{pair_name}：计算权逆矩阵失败: {e}")
                P_inv = np.zeros_like(P)

            # 计算单位权中误差
            VtPV = V.T @ P @ V
            dof = num_common - 5  # 自由度
            if dof <= 0:
                sigma0 = self.m0  # 使用先验中误差
            else:
                sigma0 = math.sqrt(VtPV[0, 0] / dof) if VtPV[0, 0] > 0 else self.m0

            # 计算Qvv（残差协方差矩阵）
            ATPA = A_T @ P @ A
            inv_ATPA = self.safe_matrix_inversion(ATPA)
            Qvv = P_inv - A @ inv_ATPA @ A_T

            # 自适应阈值计算
            d = 3.5 + 82 / (81 + (sigma0 / self.m0) ** 4)

            # 重新计算权矩阵P（选权迭代核心，默认Lpvs方法）
            P_pre = P.copy()
            for i in range(num_common):
                if P[i, i] < 1e-10:
                    continue  # 跳过已标记为误差点的点

                # 计算检验统计量
                if sigma0 < 1e-10 or Qvv[i, i] < 1e-10:
                    wi = 0
                    Ti = 0
                else:
                    wi = abs(V[i, 0]) / (sigma0 * math.sqrt(Qvv[i, i]))
                    Ti = (V[i, 0] ** 2) / (sigma0 ** 2 * Qvv[i, i] * P[i, i])

                # 确定迭代权重（默认METHOD_ID=1，Lpvs方法）
                if loop_num1 <= 3:
                    K = 1.0
                else:
                    K = 3.29  # 99.9%置信水平对应的卡方分布分位数

                if METHOD_ID == 1:
                    # Lpvs权重函数（默认方法）
                    if Ti <= K:
                        P[i, i] = 1.0
                    else:
                        P[i, i] = 1.0 / Ti
                elif METHOD_ID == 2:
                    # LD3方法
                    if Ti <= K:
                        P[i, i] = 1.0
                    elif (loop_num1 == 2 or loop_num1 == 3) and Ti > K:
                        P[i, i] = math.exp(-(Ti ** 2.2)) ** 0.05
                    elif loop_num1 > 3 and Ti > K:
                        P[i, i] = math.exp(-(Ti ** 1.5)) ** 0.05
                elif METHOD_ID == 3:
                    # LD2方法
                    if loop_num1 == 1 and wi <= 2:
                        P[i, i] = 1.0
                    elif (loop_num1 == 2 or loop_num1 == 3) and wi > 2:
                        P[i, i] = math.exp(-(wi ** 4.4)) ** 0.05
                    elif loop_num1 > 3 and wi > 2:
                        P[i, i] = math.exp(-(wi ** 3.0)) ** 0.05
                elif METHOD_ID == 4:
                    # LOH方法
                    if abs(wi) <= 2:
                        P[i, i] = 1.0
                    else:
                        P[i, i] = 1.0 / (wi ** 2)

                # 标记误差点（权值低于阈值的点为误差点）
                if P[i, i] < OUTLIER_WEIGHT_THRESHOLD:
                    errorPoints.add(cPixels[i])

            # 检查迭代终止条件
            DP = np.abs(P_pre - P)
            max_dp = np.max(DP) if DP.size > 0 else 0
            if max_dp < 0.001 or loop_num1 > 30:
                print(f"像对{pair_name}：迭代终止：迭代次数={loop_num1}, 最大权值变化={max_dp:.6f}")
                break  # 外层循环终止

        # 筛选粗差点（仅4σ~100σ的误差点）
        Bx = 1.0
        By = Bx * u
        Bz = Bx * v

        # 重新计算旋转矩阵
        cos_phi = math.cos(phi)
        sin_phi = math.sin(phi)
        cos_omega = math.cos(omega)
        sin_omega = math.sin(omega)
        cos_kappa = math.cos(kappa)
        sin_kappa = math.sin(kappa)

        a1 = cos_phi * cos_kappa - sin_phi * sin_omega * sin_kappa
        a2 = -cos_phi * sin_kappa - sin_phi * sin_omega * cos_kappa
        a3 = -sin_phi * cos_omega
        b1 = cos_omega * sin_kappa
        b2 = cos_omega * cos_kappa
        b3 = -sin_omega
        c1 = sin_phi * cos_kappa + cos_phi * sin_omega * sin_kappa
        c2 = -sin_phi * sin_kappa + cos_phi * sin_omega * cos_kappa
        c3 = cos_phi * cos_omega

        gross_error_dict = {}  # 仅存储粗差点：key=点ID（str），value=(err_val_mm, err_multiple)
        gross_error_count = 0

        # 计算每个误差点的信息，仅筛选粗差点
        for pid in errorPoints:
            try:
                pix1 = img1[pid]
                pix2 = img2[pid]

                X1 = pix1.x - img1.getInner().x0
                Y1 = pix1.y - img1.getInner().y0
                Z1 = -f

                x2 = pix2.x - img2.getInner().x0
                y2 = pix2.y - img2.getInner().y0

                X2 = a1 * x2 + a2 * y2 - a3 * f
                Y2 = b1 * x2 + b2 * y2 - b3 * f
                Z2 = c1 * x2 + c2 * y2 - c3 * f

                denominator = X1 * Z2 - Z1 * X2
                if abs(denominator) < 1e-10:
                    continue

                N1 = (Bx * Z2 - Bz * X2) / denominator
                N2 = (Bx * Z1 - Bz * X1) / denominator

                # 计算误差大小（mm，保留正负号）
                if abs(N2) < 1e-10:
                    err_val_mm = 0.0
                else:
                    err_val_mm = (N1 * Y1 - By) / N2 - Y2

                # 计算误差倍数（绝对值，σ）
                err_val_um = err_val_mm * 1000.0
                err_multiple = abs(err_val_um) / (self.m0 * 1000.0)

                # 仅保留4σ~100σ的粗差点
                if MIN_SIGMA <= err_multiple <= MAX_SIGMA:
                    gross_error_dict[str(pid)] = (err_val_mm, err_multiple)
                    gross_error_count += 1

            except Exception as e:
                print(f"像对{pair_name}：计算误差点时出错（点ID: {pid}）: {e}")
                continue

        # 整理该像对的统计信息
        pair_stats = {
            "pair_name": pair_name,
            "img1_id": img1.getID(),
            "img2_id": img2.getID(),
            "num_common_pixels": num_common,
            "error_point_count": len(errorPoints),
            "gross_error_count": gross_error_count,
            "sigma0_um": sigma0 * 1000.0
        }

        print(f"像对{pair_name}：检测完成 - 误差点总数={len(errorPoints)}, 筛选后粗差点={gross_error_count}个")
        return gross_error_dict, pair_stats

    def generate_single_pair_txt(self, output_name, gross_error_dict, pair_stats):
        """生成单个像对的独立TXT文件"""
        try:
            with open(output_name, 'w', encoding='utf-8') as f:
                # 写入文件头
                f.write("=" * 90 + "\n")
                f.write(f"立体像对粗差检测结果（{pair_stats['pair_name']}像对）\n")
                f.write("=" * 90 + "\n")

                # 写入配置参数
                f.write("一、配置参数说明\n")
                f.write("-" * 50 + "\n")
                f.write(f"像点量测中误差：±{self.m0 * 1000:.1f}μm\n")
                f.write(f"粗差筛选范围：{MIN_SIGMA}σ ≤ 误差倍数 ≤ {MAX_SIGMA}σ\n")
                f.write(f"误差点标记阈值：权值 < {OUTLIER_WEIGHT_THRESHOLD}\n")
                f.write(f"检测方法：{'Lpvs' if METHOD_ID == 1 else ['LD3', 'LD2', 'LOH'][METHOD_ID - 2]}\n")
                f.write(f"摄影比例尺：1:{self.photographyScale}\n")
                f.write(f"像对信息：影像{pair_stats['img1_id']} - 影像{pair_stats['img2_id']}\n")
                f.write("\n")

                # 写入统计信息
                f.write("二、检测统计信息\n")
                f.write("-" * 50 + "\n")
                f.write(f"公共像素点数：{pair_stats['num_common_pixels']}个\n")
                f.write(f"检测到的误差点总数：{pair_stats['error_point_count']}个\n")
                f.write(f"筛选后粗差点数（{MIN_SIGMA}σ~{MAX_SIGMA}σ）：{pair_stats['gross_error_count']}个\n")
                f.write(f"单位权中误差：{pair_stats['sigma0_um']:.3f}μm\n")
                f.write("\n")

                # 写入核心定义说明
                f.write("三、核心概念定义\n")
                f.write("-" * 50 + "\n")
                f.write(f"1. 粗差点：误差倍数在{MIN_SIGMA}σ~{MAX_SIGMA}σ之间的误差点（本文件仅显示此类点）\n")
                f.write("2. 误差倍数：绝对值表示粗差严重程度，与像点量测中误差（2.8μm）的比值\n")
                f.write("\n")

                # 写入粗差点详细信息（仅粗差）
                f.write("四、粗差点详细信息\n")
                f.write("-" * 80 + "\n")
                f.write(f"{'序号':<6}{'点ID':<10}{'误差大小(mm)':<18}{'误差倍数(σ)':<20}\n")
                f.write("-" * 80 + "\n")

                # 按点ID升序排列
                sorted_pids = sorted(gross_error_dict.keys(), key=lambda x: int(x))
                if not sorted_pids:
                    f.write("该像对未检测到符合条件的粗差点\n")
                else:
                    for seq, pid in enumerate(sorted_pids, 1):
                        err_val, err_mult = gross_error_dict[pid]
                        f.write(f"{seq:<6}{pid:<10}{err_val:.6f}{'':<2}{err_mult:.4f}\n")

                # 写入文件尾
                f.write("-" * 80 + "\n")
                f.write(f"结果生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"备注：仅显示{MIN_SIGMA}σ~{MAX_SIGMA}σ的粗差点，共{len(sorted_pids)}个\n")
                f.write("=" * 90 + "\n")

            print(f"TXT独立文件已生成：{output_name}")
        except Exception as e:
            print(f"生成{pair_stats['pair_name']}像对TXT文件失败: {e}")
            import traceback
            traceback.print_exc()
            return -1

    def generate_single_pair_csv(self, output_name, gross_error_dict):
        """生成单个像对的独立CSV文件"""
        try:
            # 构建CSV表头
            csv_headers = ["点ID", "误差大小(mm)", "误差倍数(σ)"]

            # 构建CSV数据
            csv_data = []
            # 按点ID升序排列
            sorted_pids = sorted(gross_error_dict.keys(), key=lambda x: int(x))
            for pid in sorted_pids:
                err_val, err_mult = gross_error_dict[pid]
                csv_data.append([
                    pid,
                    round(err_val, 6),
                    round(err_mult, 4)
                ])

            # 写入CSV文件（使用utf-8-sig避免中文乱码）
            df = pd.DataFrame(csv_data, columns=csv_headers)
            df.to_csv(output_name, index=False, encoding='utf-8-sig')

            print(f"CSV独立文件已生成：{output_name}")
        except Exception as e:
            print(f"生成CSV文件失败: {e}")
            import traceback
            traceback.print_exc()
            return -1

    def generate_combined_txt(self, output_name, sorted_point_ids):
        """生成整合版TXT文件"""
        try:
            with open(output_name, 'w', encoding='utf-8') as f:
                # 写入文件头
                f.write("=" * 150 + "\n")
                f.write("立体像对粗差检测结果（双像对整合版）\n")
                f.write("=" * 150 + "\n")

                # 写入配置参数
                f.write("一、配置参数说明\n")
                f.write("-" * 50 + "\n")
                f.write(f"像点量测中误差：±{self.m0 * 1000:.1f}μm\n")
                f.write(f"粗差筛选范围：{MIN_SIGMA}σ ≤ 误差倍数 ≤ {MAX_SIGMA}σ\n")
                f.write(f"误差点标记阈值：权值 < {OUTLIER_WEIGHT_THRESHOLD}\n")
                f.write(f"检测方法：{'Lpvs' if METHOD_ID == 1 else ['LD3', 'LD2', 'LOH'][METHOD_ID - 2]}\n")
                f.write(f"处理像对：{[f'{pair[0] + 1}-{pair[1] + 1}' for pair in PROCESS_PAIRS]}（共{len(PROCESS_PAIRS)}个）\n")
                f.write("\n")

                # 写入每个像对的统计信息
                f.write("二、各像对检测统计信息\n")
                f.write("-" * 50 + "\n")
                for pair_result in self.all_pair_results:
                    stats = pair_result["pair_stats"]
                    f.write(f"像对{stats['pair_name']}[影像({stats['img1_id']}) - 影像({stats['img2_id']})]：\n")
                    f.write(f"  - 公共像素点数：{stats['num_common_pixels']}个\n")
                    f.write(f"  - 误差点总数：{stats['error_point_count']}个\n")
                    f.write(f"  - 粗差点数（{MIN_SIGMA}σ~{MAX_SIGMA}σ）：{stats['gross_error_count']}个\n")
                    f.write(f"  - 单位权中误差：{stats['sigma0_um']:.3f}μm\n")
                    f.write("\n")

                # 写入核心定义说明
                f.write("三、核心概念定义与表格规则\n")
                f.write("-" * 50 + "\n")
                f.write(f"1. 粗差点：仅显示误差倍数在{MIN_SIGMA}σ~{MAX_SIGMA}σ之间的点，非粗差不展示\n")
                f.write("2. 整合规则：仅显示“至少在一个像对中是粗差”的点，同名点若为粗差则展示对应信息\n")
                f.write('3. 表格标注："\\\" 表示该点在对应像对中不是粗差（非误差点或误差倍数超出范围）\n')
                f.write("4. 误差倍数：绝对值表示粗差严重程度，与像点量测中误差（2.8μm）的比值\n")
                f.write("\n")

                # 写入整合粗差详细信息
                f.write("四、整合粗差详细信息（按点ID升序排列）\n")
                f.write("-" * 200 + "\n")

                # 构建表头
                header = f"{'序号':<6}{'点ID':<10}"
                for pair_result in self.all_pair_results:
                    pair_name = pair_result["pair_name"]
                    header += f"{pair_name} 误差大小(mm)".ljust(22)
                    header += f"{pair_name} 误差倍数(σ)".ljust(18)
                f.write(header + "\n")
                f.write("-" * 200 + "\n")

                # 写入每行数据
                if not sorted_point_ids:
                    f.write("所有像对均未检测到符合条件的粗差点\n")
                else:
                    for seq, point_id in enumerate(sorted_point_ids, 1):
                        line = f"{seq:<6}{point_id:<10}"
                        for pair_result in self.all_pair_results:
                            gross_dict = pair_result["gross_error_dict"]
                            if point_id in gross_dict:
                                err_val, err_mult = gross_dict[point_id]
                                line += f"{err_val:.6f}".ljust(22)
                                line += f"{err_mult:.4f}".ljust(18)
                            else:
                                line += "\\".ljust(22)
                                line += "\\".ljust(18)
                        f.write(line + "\n")

                # 写入文件尾
                f.write("-" * 200 + "\n")
                f.write(f"结果生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"备注：仅显示{MIN_SIGMA}σ~{MAX_SIGMA}σ的粗差点，共{len(sorted_point_ids)}个唯一粗差点\n")
                f.write("=" * 150 + "\n")

            print(f"\n整合版TXT文件已生成：{output_name}")
        except Exception as e:
            print(f"生成整合版TXT文件失败: {e}")
            import traceback
            traceback.print_exc()
            return -1

    def generate_combined_csv(self, output_name, sorted_point_ids):
        """生成整合版CSV文件（仅显示粗差，同名粗差均展示，非粗差填“\”）"""
        try:
            # 构建CSV表头
            csv_headers = ["点ID"]
            for pair_result in self.all_pair_results:
                pair_name = pair_result["pair_name"]
                csv_headers.append(f"{pair_name} 误差大小(mm)")
                csv_headers.append(f"{pair_name} 误差倍数(σ)")

            # 构建CSV数据（仅粗差）
            csv_data = []
            for point_id in sorted_point_ids:
                row = [point_id]
                for pair_result in self.all_pair_results:
                    gross_dict = pair_result["gross_error_dict"]
                    if point_id in gross_dict:
                        err_val, err_mult = gross_dict[point_id]
                        row.append(round(err_val, 6))
                        row.append(round(err_mult, 4))
                    else:
                        row.append("\\")
                        row.append("\\")
                csv_data.append(row)

            # 写入CSV文件（使用utf-8-sig避免中文乱码）
            df = pd.DataFrame(csv_data, columns=csv_headers)
            df.to_csv(output_name, index=False, encoding='utf-8-sig')

            print(f"整合版CSV文件已生成：{output_name}")
        except Exception as e:
            print(f"生成整合版CSV文件失败: {e}")
            import traceback
            traceback.print_exc()
            return -1

    def process(self, ioe_file_name, gcp_file_name, pixel_file_name, combined_txt, combined_csv):
        """主处理函数：独立输出（仅粗差）+ 整合输出（仅粗差）双模式"""
        print("=" * 80)
        print("立体像对粗差检测")
        print("=" * 80)
        print(f"配置参数：")
        print(f"- 像点量测中误差：{self.m0 * 1000:.1f}μm")
        print(f"- 粗差筛选范围：{MIN_SIGMA}σ ~ {MAX_SIGMA}σ（仅显示此类点）")
        print(f"- 误差点标记阈值：权值<{OUTLIER_WEIGHT_THRESHOLD}")
        print(f"- 检测方法：{'Lpvs' if METHOD_ID == 1 else ['LD3', 'LD2', 'LOH'][METHOD_ID - 2]}")
        print(f"- 处理像对：{[f'{pair[0] + 1}-{pair[1] + 1}' for pair in PROCESS_PAIRS]}")
        print("=" * 80)

        # 读取数据（支持3个影像+负号标识）
        ret = self.read_test_file(ioe_file_name, gcp_file_name, pixel_file_name)
        if ret != 0:
            print(f"数据读取失败，错误代码: {ret}")
            return ret

        # 验证影像数量
        if len(self.images) < IMAGE_COUNT:
            print(f"错误：只读取到{len(self.images)}个影像（需要至少{IMAGE_COUNT}个）")
            return -1

        # 处理每个像对（生成独立输出+收集整合数据）
        for pair_idx, (img_idx1, img_idx2) in enumerate(PROCESS_PAIRS):
            pair_name = f"{img_idx1 + 1}-{img_idx2 + 1}"
            img1 = self.images[img_idx1]
            img2 = self.images[img_idx2]

            # 处理单个像对
            gross_error_dict, pair_stats = self.process_single_pair(img1, img2, pair_name)
            if gross_error_dict is None or pair_stats is None:
                print(f"像对{pair_name}处理失败，跳过")
                continue

            # 存储该像对的结果
            self.all_pair_results.append({
                "pair_name": pair_name,
                "gross_error_dict": gross_error_dict,
                "pair_stats": pair_stats
            })

            # 生成该像对的独立输出文件
            base_dir = os.path.dirname(combined_txt)
            single_txt = os.path.join(base_dir, f"粗差检测结果_{pair_name}像对.txt")
            single_csv = os.path.join(base_dir, f"粗差检测结果_{pair_name}像对.csv")
            self.generate_single_pair_txt(single_txt, gross_error_dict, pair_stats)
            self.generate_single_pair_csv(single_csv, gross_error_dict)

        # 验证是否有有效结果
        if len(self.all_pair_results) == 0:
            print("错误：所有像对处理失败，无法生成输出文件")
            return -1

        # 合并所有粗差点ID，去重后按升序排列（仅保留至少在一个像对中是粗差的点）
        all_point_ids = set()
        for pair_result in self.all_pair_results:
            all_point_ids.update(pair_result["gross_error_dict"].keys())

        # 按点ID升序排序
        sorted_point_ids = sorted(all_point_ids, key=lambda x: int(x))
        print(f"\n合并后共找到{len(sorted_point_ids)}个唯一粗差点（按ID升序排列）")

        # 生成整合版输出文件
        self.generate_combined_txt(combined_txt, sorted_point_ids)
        self.generate_combined_csv(combined_csv, sorted_point_ids)

        print(f"\n" + "=" * 80)
        print(f"处理完成！所有文件已生成")
        print(f"- 独立输出：每个像对单独的TXT+CSV文件（共{len(PROCESS_PAIRS) * 2}个文件）")
        print(f"- 整合输出：{combined_txt}")
        print(f"- 整合输出：{combined_csv}")
        print("=" * 80)
        return 0

    def read_test_file(self, ioe_file_name, gcp_file_name, pixel_file_name):
        """读取测试数据文件"""
        # 读取内方位元素文件（所有影像共用同一内方位元素）
        inner = None
        try:
            with open(ioe_file_name, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]  # 读取所有非空行
                if len(lines) < 2:
                    print("内方位元素文件格式错误")
                    return -1

                # 读取内方位元素（第二行）
                inner = Inner()
                parts = list(map(float, lines[1].split()))
                if len(parts) < 3:
                    print("内方位元素数据错误")
                    return -1
                inner.f, inner.x0, inner.y0 = parts[0], parts[1], parts[2]

        except Exception as e:
            print(f"打开内方位元素文件失败: {e}")
            return -1

        # 读取地面控制点文件
        try:
            with open(gcp_file_name, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]
                for line in lines:
                    parts = list(map(float, line.split()))
                    id = int(parts[0])
                    if id == -99:
                        break
                    if len(parts) < 4:
                        print(f"控制点数据错误: {line}")
                        continue
                    x, y, z = parts[1], parts[2], parts[3]
                    self.GCPs.append(GCP(id, x, y, z))
            print(f"读取到{len(self.GCPs)}个地面控制点")

        except Exception as e:
            print(f"打开地面控制点文件失败: {e}")
            return -1

        # 读取像素文件
        try:
            with open(pixel_file_name, 'r') as f:
                lines = [line.strip() for line in f if line.strip()]  # 读取所有非空行
                line_idx = 0
                img_count = 0  # 已读取的影像数量

                # 跳过前3行（文件头信息）
                while line_idx < len(lines) and not self.is_valid_image_id(lines[line_idx]):
                    line_idx += 1

                # 循环读取3个影像
                while line_idx < len(lines) and img_count < IMAGE_COUNT:
                    current_line = lines[line_idx]
                    # 验证当前行是否为影像标识（支持负号）
                    if not self.is_valid_image_id(current_line):
                        print(f"跳过无效行（非影像标识）: {current_line}")
                        line_idx += 1
                        continue

                    # 解析影像标识（支持负号转换为整数）
                    img_id = int(current_line)
                    line_idx += 1
                    print(f"第{img_count + 1}幅影像标识: {img_id}")

                    # 创建影像实例
                    img = Image()
                    img.setID(img_id)
                    img.setIOE(inner)

                    # 读取当前影像的像素点
                    while line_idx < len(lines):
                        line = lines[line_idx]
                        parts = list(map(float, line.split())) if line.strip() else []
                        if not parts:
                            line_idx += 1
                            continue
                        if len(parts) < 3:
                            # 遇到下一个影像标识或文件结束
                            if len(parts) == 1 and self.is_valid_image_id(str(int(parts[0]))):
                                break  # 准备读取下一个影像
                            print(f"像素数据错误: {line}")
                            line_idx += 1
                            continue

                        pid = int(parts[0])
                        if pid == -99:
                            line_idx += 1
                            break  # 当前影像像素点读取结束

                        x, y = parts[1], parts[2]
                        img.insert(ImagePixel(pid, x, y))
                        line_idx += 1

                    # 添加到影像列表
                    self.images.append(img)
                    img_count += 1

            print(f"成功读取{len(self.images)}幅影像（支持负号标识）")

        except Exception as e:
            print(f"打开像素文件失败: {e}")
            import traceback
            traceback.print_exc()
            return -1

        return 0


def main():
    """主函数"""
    # 配置文件路径（数据放在与py文件同级的data文件夹中）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "data")

    # 确保数据目录存在
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"创建数据目录: {data_dir}")
        print("请将数据文件（PRECAI.DAT、PRECKI.DAT、PREPHIy10.DAT）放入该目录")
        return -1

    # 构建文件路径
    ioe_file = os.path.join(data_dir, "PRECAI.DAT")
    gcp_file = os.path.join(data_dir, "PRECKI.DAT")
    pixel_file = os.path.join(data_dir, "PREPHIy10.DAT")

    # 整合版输出路径
    combined_txt = os.path.join(data_dir, "粗差检测结果_双像对整合版.txt")
    combined_csv = os.path.join(data_dir, "粗差检测结果_双像对整合版.csv")

    # 检查文件是否存在
    missing_files = []
    for file_path in [ioe_file, gcp_file, pixel_file]:
        if not os.path.exists(file_path):
            missing_files.append(os.path.basename(file_path))

    if missing_files:
        print(f"错误：找不到以下文件：{', '.join(missing_files)}")
        print(f"请确保这些文件放在 {data_dir} 目录下")
        return -1

    # 初始化并运行检测
    error_detection = ErrorDetection()
    return error_detection.process(ioe_file, gcp_file, pixel_file, combined_txt, combined_csv)


if __name__ == "__main__":
    # 运行主程序
    exit_code = main()