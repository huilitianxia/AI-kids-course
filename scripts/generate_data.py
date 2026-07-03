"""
洪水预测数据集生成脚本
生成一个包含多个特征的合成洪水预测数据集
供教学演示用
"""

import json
import random
import math

random.seed(42)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def generate_flood_dataset(n=500):
    """
    生成洪水预测数据集
    特征说明：
    - rainfall_3day: 过去3天累积降雨量 (mm)
    - river_level: 当前河流水位 (m)
    - soil_moisture: 土壤湿度 (%)
    - upstream_flow: 上游流量 (m³/s)
    - historical_floods: 过去5年洪水次数
    - elevation: 该地区海拔 (m)
    - drainage_quality: 排水系统质量评分 (1-10)
    - temp: 当日气温 (°C)
    目标变量：
    - flood: 是否发生洪水 (0=否, 1=是)
    """
    data = []

    for i in range(n):
        # 生成特征
        rainfall_3day = random.gauss(80, 40)
        rainfall_3day = max(0, min(300, rainfall_3day))

        river_level = random.gauss(3.5, 1.5)
        river_level = max(0.5, min(10, river_level))

        soil_moisture = random.gauss(55, 20)
        soil_moisture = max(10, min(100, soil_moisture))

        upstream_flow = random.gauss(200, 100)
        upstream_flow = max(10, min(800, upstream_flow))

        historical_floods = random.randint(0, 5)

        elevation = random.gauss(50, 30)
        elevation = max(5, min(200, elevation))

        drainage_quality = random.randint(1, 10)

        temp = random.gauss(25, 8)
        temp = max(5, min(42, temp))

        # 基于物理逻辑计算洪水概率
        score = 0
        score += (rainfall_3day - 80) / 40 * 2.0      # 降雨量影响大
        score += (river_level - 3.5) / 1.5 * 1.8      # 河流水位影响大
        score += (soil_moisture - 55) / 20 * 0.8      # 土壤湿度中等影响
        score += (upstream_flow - 200) / 100 * 1.2    # 上游流量较大影响
        score += (historical_floods - 2.5) / 2 * 0.6  # 历史记录小影响
        score -= (elevation - 50) / 30 * 1.0           # 海拔越高越安全
        score -= (drainage_quality - 5.5) / 2.5 * 0.7 # 排水好则减少洪水
        score += random.gauss(0, 0.5)                  # 随机噪声

        flood_prob = sigmoid(score)
        flood = 1 if random.random() < flood_prob else 0

        data.append({
            "id": i + 1,
            "rainfall_3day": round(rainfall_3day, 1),
            "river_level": round(river_level, 2),
            "soil_moisture": round(soil_moisture, 1),
            "upstream_flow": round(upstream_flow, 1),
            "historical_floods": historical_floods,
            "elevation": round(elevation, 1),
            "drainage_quality": drainage_quality,
            "temp": round(temp, 1),
            "flood": flood
        })

    return data

def main():
    print("正在生成洪水预测数据集...")
    data = generate_flood_dataset(500)

    flood_count = sum(1 for d in data if d["flood"] == 1)
    print(f"总样本数: {len(data)}")
    print(f"洪水事件: {flood_count} ({flood_count/len(data)*100:.1f}%)")
    print(f"非洪水:   {len(data)-flood_count} ({(len(data)-flood_count)/len(data)*100:.1f}%)")

    # 保存为JSON
    with open("flood_dataset.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"\n数据集已保存到 flood_dataset.json")
    print("\n前3条样本预览：")
    for d in data[:3]:
        print(d)

    return data

if __name__ == "__main__":
    main()
