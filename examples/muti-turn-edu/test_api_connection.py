#!/usr/bin/env python3
"""
测试脚本：验证 LLM API 连接和评估功能
"""

import sys
sys.path.append("/inspire/hdd/project/ai4education/public/edurl_slime_26/slime/examples/muti-turn-edu")

import requests
import time

API_URL = "https://gajdkq5cekeecghckemqcoojja9kg9cq.openapi-qb-ai.sii.edu.cn" + "/v1/chat/completions"
API_KEY = "2uuD5+89UvtRc4nCn5ZMjQyArLh37ndg3Q5fMeZl7p0="
MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507"

def test_api_connection():
    """测试 API 连接"""
    print("🔍 测试 LLM API 连接...")
    print(f"  URL: {API_URL}")
    print(f"  Model: {MODEL_NAME}")

    # 简单的测试请求
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "user", "content": "请简要评估这个题目的质量（1-5分）：1+1=?"}
        ],
        "temperature": 0.3,
        "max_tokens": 500
    }

    try:
        print("\n📡 发送测试请求...")
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()

        print(f"✅ API 连接成功！HTTP 状态码: {response.status_code}")

        # 解析响应
        response_json = response.json()
        print(f"\n📊 响应字段: {list(response_json.keys())}")

        if "choices" in response_json:
            llm_output = response_json["choices"][0]["message"]["content"]
            print(f"\n🤖 LLM 输出:\n{llm_output}")
        else:
            print(f"⚠️  响应格式不完整: {response_json}")

        return True

    except requests.exceptions.RequestException as e:
        print(f"❌ API 连接失败: {e}")
        return False
    except Exception as e:
        print(f"❌ 解析错误: {e}")
        return False

def test_evaluate_education_response():
    """测试评估函数（需要导入）"""
    print("\n\n" + "=" * 100)
    print("🧪 测试完整评估流程...")
    print("=" * 100)

    try:
        from generate_with_edu import evaluate_education_response, extract_question_from_text

        # 测试数据
        test_question = "请设计一道考察分数加法的题目"
        test_response = """
【题目情境】
小明在制作蛋糕，需要 3/4 杯面粉和 1/2 杯糖。他想知道总共需要多少杯的原料。

【题干】
小明要制作蛋糕，需要 3/4 杯面粉和 1/2 杯糖。请问总共需要多少杯的原料？

【正确答案】
5/4 杯（或 1 又 1/4 杯）

【详细解析】
1. 首先将分数转换为相同分母：3/4 和 2/4
2. 然后分子相加：3 + 2 = 5
3. 保持分母不变：5/4
4. 如果需要，可以转换为带分数：1 又 1/4

【知识点说明】
本题考查的是分数加法，是小学数学的重要知识点。

【教学建议】
可以在课堂上通过实物演示（如实际测量）来帮助学生理解分数加法的概念。
"""

        print(f"\n📝 测试题目:\n{test_question}")
        print(f"\n✨ 生成的题目:\n{test_response[:200]}...")

        # 调用评估函数
        print(f"\n🔄 开始评估...")
        start_time = time.time()
        result = evaluate_education_response(
            response=test_response,
            question=test_question,
            raise_on_error=False
        )
        evaluation_time = time.time() - start_time

        print(f"\n✅ 评估完成！耗时: {evaluation_time:.2f}s")
        print(f"📊 总分: {result['total_score']}/25.0")
        print(f"🎯 标准化分数: {result['normalized_score']:.4f}")

        score_keys = ["题干质量", "情境质量", "解析质量", "教学适用性", "价值观引导"]
        print(f"\n📋 详细评分:")
        for key in score_keys:
            if key in result:
                score_info = result[key]
                if isinstance(score_info, dict):
                    print(f"  {key}: {score_info.get('score', 0)}/5.0")

        return True

    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False
    except Exception as e:
        print(f"❌ 评估错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("=" * 100)
    print("🚀 SLIME LLM API 连接测试")
    print("=" * 100)
    print()

    # 测试 API 连接
    api_ok = test_api_connection()

    # 测试评估函数
    eval_ok = test_evaluate_education_response()

    print("\n" + "=" * 100)
    print("📊 测试总结")
    print("=" * 100)
    print(f"  API 连接: {'✅' if api_ok else '❌'}")
    print(f"  评估功能: {'✅' if eval_ok else '❌'}")

    if api_ok and eval_ok:
        print("\n🎉 所有测试通过！你现在可以运行 SLIME 训练了。")
        sys.exit(0)
    else:
        print("\n⚠️  某些测试失败，请检查配置后重试。")
        sys.exit(1)