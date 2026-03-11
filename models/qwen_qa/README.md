# qwen_qa

# EXAMPLE OF USAGE


```
from utils import ModelMessageDict,send_messasge
tt = ModelMessageDict()
tt.add_text_content("What's in this image?")
tt.add_img_content('image_url',path_to_img = 'turismObjectsRewewByLLM.png')
result = send_messasge([tt])



```

# SEND MESSAGE OUT EXAMPLE

(True, "So, let's look at the image. First, there's a desk with a computer monitor displaying various data visualizations—bar charts, line graphs, a pie chart. Then, next to the monitor, there's a framed map, maybe of Taiwan? The desk also has a keyboard, mouse, some papers with charts, a notebook, a pencil holder with pens. There's a desk lamp providing light. The setting seems to be an office or study area focused on data analysis or research. Let's list all elements: computer monitor with graphs, desk lamp, framed map, keyboard, mouse, papers with charts, notebook, pencil holder. Need to describe the #scene clearly.\n</think>\n\nThis image depicts a **workstation setup** focused on data analysis or research, featuring several key elements:  \n\n- #**Computer Monitor**: Displays multiple data visualizations, including bar charts, line graphs, and a pie chart (all in shades of blue), suggesting #statistical or analytical work.  \n- **Desk Lamp**: A modern, adjustable desk lamp with a black shade illuminates the workspace, casting a warm glow.  \n- #**Framed Map**: To the right of the monitor, a framed map (appearing to be of Taiwan, with color-coded regions) is mounted on a corkboard, possibly for #geographical reference.  \n- **Desk Items**:  \n  - A white keyboard and mouse.  \n  - Scattered papers with additional charts/graphs (matching the #monitor’s data theme).  \n  - A dark notebook or journal.  \n  - A pencil holder with pens/pencils.  \n\nThe overall scene conveys a **focused, #professional environment**—likely used for tasks like data science, market research, or geographic analysis—lit by the desk lamp in a dimly lit room.")