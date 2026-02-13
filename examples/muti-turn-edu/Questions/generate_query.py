import json
import random


# 读取知识点JSON文件
def load_knowledge(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


# 年级配置
GRADES_CONFIG = {
    "一年级": {"level": "小学", "semesters": ["上学期", "下学期"]},
    "二年级": {"level": "小学", "semesters": ["上学期", "下学期"]},
    "三年级": {"level": "小学", "semesters": ["上学期", "下学期"]},
    "四年级": {"level": "小学", "semesters": ["上学期", "下学期"]},
    "五年级": {"level": "小学", "semesters": ["上学期", "下学期"]},
    "六年级": {"level": "小学", "semesters": ["上学期", "下学期"]},
    "七年级": {"level": "初中", "semesters": ["上学期", "下学期"]},
    "八年级": {"level": "初中", "semesters": ["上学期", "下学期"]},
    "九年级": {"level": "初中", "semesters": ["上学期", "下学期"]},
}

# 题目类型
QUESTION_TYPES = ["选择题", "填空题", "计算题", "应用题", "解答题", "证明题", "作图题"]

# 难度等级
DIFFICULTY_LEVELS = ["简单", "容易", "基础", "中等", "中等偏上", "较难", "稍高"]

# 使用场景
SCENARIOS = [
    "课堂练习",
    "课后作业",
    "单元测试",
    "期中复习",
    "期末复习",
    "课前预习",
    "巩固练习",
    "拓展提高",
    "查漏补缺",
    "知识检测",
]

# 教学目的
TEACHING_PURPOSES = [
    "考察学生对{topic}的理解",
    "检测学生对{topic}的掌握情况",
    "帮助学生理解{topic}的概念",
    "锻炼学生的{topic}运算能力",
    "考查学生对{topic}的综合掌握能力",
    "帮助学生建立{topic}的概念",
    "检验学生{topic}的学习效果",
    "巩固学生对{topic}的认识",
    "提高学生{topic}的应用能力",
    "训练学生{topic}的解题技巧",
]

# 题目要求
REQUIREMENTS = [
    "题目要适合{grade}{semester}的学生",
    "题目最好能结合生活实际",
    "希望题目能融入生活情境",
    "题目需要结合生活情境",
    "希望题目有实际生活背景",
    "题目最好是和生活实际相关的",
    "希望题目能结合具体情境",
    "题目要贴近学生生活",
    "希望是一道有趣的题目",
    "题目要具有启发性",
]

# 额外说明
EXTRA_NOTES = [
    "难度{difficulty}即可",
    "难度控制在{difficulty}",
    "难度可以{difficulty}一点",
    "难度适中",
    "",
    "同时锻炼他们的计算能力",
    "既考察概念理解，又能锻炼计算能力",
    "让学生学会在实际中进行数学应用",
    "帮助学生加深理解",
    "",
]

# 问题模板 - 简单型
SIMPLE_TEMPLATES = [
    "我需要一道关于{topic}的{question_type}，{purpose}。题目要适合{grade}{semester}的学生{scenario}。",
    "我正在教授{grade}学生{topic}，希望能找一道{question_type}来{purpose}。难度{difficulty}即可。",
    "请给我一道{grade}{semester}{topic}的{question_type}，用于{scenario}。",
    "我想要一道{grade}的{question_type}来检测学生对{topic}的理解。{requirement}",
    "帮我出一道{topic}的题目，适合{grade}学生{scenario}，难度{difficulty}。",
]

# 问题模板 - 中等型
MEDIUM_TEMPLATES = [
    "我正在教授{grade}学生{chapter}的知识，想找一道{question_type}来练习{topic}。{requirement}，难度{difficulty}。",
    "我正在给{grade}学生讲解{topic}，需要一道{question_type}来帮助学生理解。希望题目能结合生活情境，难度{difficulty}。",
    "我需要一道{grade}{chapter}单元的{question_type}，要考察学生对{topic}的理解和应用。题目最好有实际生活背景，难度控制在{difficulty}。",
    "同学们最近在学习{topic}，我想要一道{grade}的{question_type}来检测他们对{chapter}概念的理解。{requirement}，难度适中。",
    "我正在寻找一道适合{grade}学生的{topic}的题目，用于{scenario}。{requirement}，难度可以{difficulty}一点。",
]

# 问题模板 - 复杂型
COMPLEX_TEMPLATES = [
    "我正在寻找一道适合{grade}学生的{topic}的题目，希望能整合{topic2}两个知识点的练习。题目最好是和生活实际相关的，难度可以{difficulty}一点，因为我想考查学生对{chapter}的综合掌握能力。",
    "我正给{grade}学生讲解{topic}的概念，需要一道能够明确区分相关概念的题目。希望题目能结合实际生活情境，帮助学生建立{chapter}观念。",
    "我想为{grade}学生设计一道结合生活实际的{topic}题，需要同时考察{topic2}。题目最好能同时包含这两个知识点，让学生学会在实际中进行数学应用。",
    "我正在教授{grade}学生{chapter}的知识，想找一道有趣的{topic}练习题。希望题目能融入生活情境，难度{difficulty}，既考察学生对概念的理解，又能锻炼他们的计算能力。",
    "我正在教授{grade}{semester}{chapter}的内容，需要一道能够生动体现{topic}实际应用的题目。希望题目能结合生活场景，考察学生对概念的理解，同时锻炼他们的运算能力。",
]


def get_knowledge_structure(knowledge, grade, semester):
    """获取指定年级学期的知识点结构"""
    if grade in knowledge and semester in knowledge[grade]:
        result = []
        for key, value in knowledge[grade][semester].items():
            chapter_name = value["name"]
            contents = value.get("content", [])
            result.append({"chapter": chapter_name, "topics": contents if contents else [chapter_name]})
        return result
    return []


def generate_question_request(knowledge, grade, semester):
    """生成单个题目请求"""

    knowledge_structure = get_knowledge_structure(knowledge, grade, semester)
    if not knowledge_structure:
        return None

    # 随机选择章节
    chapter_info = random.choice(knowledge_structure)
    chapter = chapter_info["chapter"]
    topics = chapter_info["topics"]

    # 随机选择知识点
    topic = random.choice(topics)
    topic2 = random.choice(topics) if len(topics) > 1 else topic

    # 确保topic2和topic不同（如果可能的话）
    if len(topics) > 1:
        while topic2 == topic:
            topic2 = random.choice(topics)

    # 随机选择其他参数
    question_type = random.choice(QUESTION_TYPES)
    difficulty = random.choice(DIFFICULTY_LEVELS)
    scenario = random.choice(SCENARIOS)
    purpose = random.choice(TEACHING_PURPOSES).format(topic=topic)
    requirement = random.choice(REQUIREMENTS).format(grade=grade, semester=semester)

    # 随机选择模板类型
    template_type = random.choices(["simple", "medium", "complex"], weights=[0.3, 0.4, 0.3])[0]

    if template_type == "simple":
        template = random.choice(SIMPLE_TEMPLATES)
    elif template_type == "medium":
        template = random.choice(MEDIUM_TEMPLATES)
    else:
        template = random.choice(COMPLEX_TEMPLATES)

    # 填充模板
    try:
        question = template.format(
            grade=grade,
            semester=semester,
            chapter=chapter,
            topic=topic,
            topic2=topic2,
            question_type=question_type,
            difficulty=difficulty,
            scenario=scenario,
            purpose=purpose,
            requirement=requirement,
        )
    except KeyError:
        # 如果模板中有未定义的变量，使用简单模板
        question = f"我需要一道关于{topic}的{question_type}，考察学生对{chapter}的理解。题目要适合{grade}{semester}的学生，难度{difficulty}。"

    return question


def generate_questions_data(knowledge, num_questions=100):
    """生成题目请求数据"""
    questions = []
    question_id = 1

    grades = list(GRADES_CONFIG.keys())

    for _ in range(num_questions):
        # 随机选择年级
        grade = random.choice(grades)
        # 随机选择学期
        semester = random.choice(GRADES_CONFIG[grade]["semesters"])

        # 生成题目请求
        question = generate_question_request(knowledge, grade, semester)

        if question:
            questions.append({"id": question_id, "question": question})
            question_id += 1

    return questions


def save_to_json(data, output_path):
    """保存为JSON文件"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def print_samples(questions, num_show=10):
    """打印样例"""
    print("\n" + "=" * 120)
    print("生成的题目请求样例：")
    print("=" * 120)

    for q in questions[:num_show]:
        print(f"\n【ID {q['id']}】")
        print(f"  {q['question']}")

    print("\n" + "=" * 120)
    print(f"共生成 {len(questions)} 条题目请求数据")


def main():
    # 读取知识点文件
    try:
        knowledge = load_knowledge("knowledge.json")
        print("✓ 成功读取 knowledge.json")
    except FileNotFoundError:
        print("✗ 未找到 knowledge.json，使用示例数据")
        # 使用示例数据
        knowledge = {
            "七年级": {
                "上学期": {
                    "1": {"name": "有理数", "content": ["正数和负数", "有理数的概念", "数轴", "相反数", "绝对值"]},
                    "2": {"name": "整式的加减", "content": ["代数式", "单项式", "多项式", "合并同类项"]},
                },
                "下学期": {
                    "5": {"name": "相交线与平行线", "content": ["对顶角", "垂线", "平行线的判定", "平行线的性质"]},
                    "6": {"name": "平面直角坐标系", "content": ["有序数对", "坐标系", "点的坐标", "坐标平移"]},
                },
            }
        }

    # 生成题目请求数据
    num_questions = 1000
    questions = generate_questions_data(knowledge, num_questions)

    # 打印样例
    print_samples(questions, num_show=15)

    # 保存为JSON文件
    output_file = "question_requests.json"
    save_to_json(questions, output_file)
    print(f"\n✓ 数据已保存到 {output_file}")

    return questions


if __name__ == "__main__":
    main()
