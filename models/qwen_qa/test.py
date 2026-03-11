from utils import ModelMessageDict,send_messasge
import json


def read_json(filename):
    with open(filename) as json_data:
        data = json.load(json_data)
        json_data.close()
    return data


def read_jsonl(filename):
    with open(filename) as f:
        data = [json.loads(line) for line in f]
        f.close()
    return data

if __name__=='__main__':
    data=read_json('/home/user/RAG/MMLongBench_Doc/results/res_custom_qwen.json')
    answer=data[1]['response']
    extractor_prompt_path='/home/user/RAG/MMLongBench_Doc/eval/prompt_for_answer_extraction.md'
    with open(extractor_prompt_path) as f:
        prompt = f.read()
    tt = ModelMessageDict()
    tt.add_text_content(prompt)
    tt.add_text_content(answer)
    #tt.add_img_content('image_url',path_to_img = '/home/user/RAG/MMLongBench_Doc/tmp/PH_2016.06.08_Economy-Final_5.png')
    result = send_messasge(tt)
    #print(result)
    print(result[1][0])