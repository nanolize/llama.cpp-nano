#include "llama-chat.h"

#include "llama.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <string_view>

#if __cplusplus >= 202000L
    #define LU8(x) (const char*)(u8##x)
#else
    #define LU8(x) u8##x
#endif

using chat_messages = std::vector<const llama_chat_message *>;

static const std::map<std::string, llm_chat_template> k_templates_by_name = {
    { "bailing",           LLM_CHAT_TEMPLATE_BAILING           },
    { "bailing-think",     LLM_CHAT_TEMPLATE_BAILING_THINK     },
    { "bailing2",          LLM_CHAT_TEMPLATE_BAILING2          },
    { "chatglm3",          LLM_CHAT_TEMPLATE_CHATGLM_3         },
    { "chatglm4",          LLM_CHAT_TEMPLATE_CHATGLM_4         },
    { "chatml",            LLM_CHAT_TEMPLATE_CHATML            },
    { "command-r",         LLM_CHAT_TEMPLATE_COMMAND_R         },
    { "deepseek",          LLM_CHAT_TEMPLATE_DEEPSEEK          },
    { "deepseek-ocr",      LLM_CHAT_TEMPLATE_DEEPSEEK_OCR      },
    { "deepseek2",         LLM_CHAT_TEMPLATE_DEEPSEEK_2        },
    { "deepseek3",         LLM_CHAT_TEMPLATE_DEEPSEEK_3        },
    { "exaone-moe",        LLM_CHAT_TEMPLATE_EXAONE_MOE        },
    { "exaone3",           LLM_CHAT_TEMPLATE_EXAONE_3          },
    { "exaone4",           LLM_CHAT_TEMPLATE_EXAONE_4          },
    { "falcon3",           LLM_CHAT_TEMPLATE_FALCON_3          },
    { "gemma",             LLM_CHAT_TEMPLATE_GEMMA             },
    { "gigachat",          LLM_CHAT_TEMPLATE_GIGACHAT          },
    { "glmedge",           LLM_CHAT_TEMPLATE_GLMEDGE           },
    { "gpt-oss",           LLM_CHAT_TEMPLATE_OPENAI_MOE        },
    { "granite",           LLM_CHAT_TEMPLATE_GRANITE_3_X       },
    { "granite-4.0",       LLM_CHAT_TEMPLATE_GRANITE_4_0       },
    { "granite-4.1",       LLM_CHAT_TEMPLATE_GRANITE_4_1       },
    { "grok-2",            LLM_CHAT_TEMPLATE_GROK_2            },
    { "hunyuan-dense",     LLM_CHAT_TEMPLATE_HUNYUAN_DENSE     },
    { "hunyuan-moe",       LLM_CHAT_TEMPLATE_HUNYUAN_MOE       },
    { "hunyuan-vl",        LLM_CHAT_TEMPLATE_HUNYUAN_VL        },
    { "kimi-k2",           LLM_CHAT_TEMPLATE_KIMI_K2           },
    { "llama2",            LLM_CHAT_TEMPLATE_LLAMA_2           },
    { "llama2-sys",        LLM_CHAT_TEMPLATE_LLAMA_2_SYS       },
    { "llama2-sys-bos",    LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS   },
    { "llama2-sys-strip",  LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP },
    { "llama3",            LLM_CHAT_TEMPLATE_LLAMA_3           },
    { "llama4",            LLM_CHAT_TEMPLATE_LLAMA4            },
    { "megrez",            LLM_CHAT_TEMPLATE_MEGREZ            },
    { "minicpm",           LLM_CHAT_TEMPLATE_MINICPM           },
    { "mistral-v1",        LLM_CHAT_TEMPLATE_MISTRAL_V1        },
    { "mistral-v3",        LLM_CHAT_TEMPLATE_MISTRAL_V3        },
    { "mistral-v3-tekken", LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN },
    { "mistral-v7",        LLM_CHAT_TEMPLATE_MISTRAL_V7        },
    { "mistral-v7-tekken", LLM_CHAT_TEMPLATE_MISTRAL_V7_TEKKEN },
    { "monarch",           LLM_CHAT_TEMPLATE_MONARCH           },
    { "openchat",          LLM_CHAT_TEMPLATE_OPENCHAT          },
    { "orion",             LLM_CHAT_TEMPLATE_ORION             },
    { "pangu-embedded",    LLM_CHAT_TEMPLATE_PANGU_EMBED       },
    { "phi3",              LLM_CHAT_TEMPLATE_PHI_3             },
    { "phi4",              LLM_CHAT_TEMPLATE_PHI_4             },
    { "rwkv-world",        LLM_CHAT_TEMPLATE_RWKV_WORLD        },
    { "seed_oss",          LLM_CHAT_TEMPLATE_SEED_OSS          },
    { "smolvlm",           LLM_CHAT_TEMPLATE_SMOLVLM           },
    { "solar-open",        LLM_CHAT_TEMPLATE_SOLAR_OPEN        },
    { "vicuna",            LLM_CHAT_TEMPLATE_VICUNA            },
    { "vicuna-orca",       LLM_CHAT_TEMPLATE_VICUNA_ORCA       },
    { "yandex",            LLM_CHAT_TEMPLATE_YANDEX            },
    { "zephyr",            LLM_CHAT_TEMPLATE_ZEPHYR            },
};

// The first entry whose markers all occur in the template text decides, so an entry comes before the
// entries its markers include.
static const struct {
    std::vector<const char *> markers;
    llm_chat_template         tmpl;
} k_template_markers[] = {
    { { "<|assistant|>", "<|end|>" },                                            LLM_CHAT_TEMPLATE_PHI_3         },
    { { "[gMASK]<sop>" },                                                        LLM_CHAT_TEMPLATE_CHATGLM_4     },
    { { "<|assistant|>", "<|user|>", "<|tool_declare|>" },                       LLM_CHAT_TEMPLATE_EXAONE_MOE    },
    { { "<|assistant|>", "<|user|>", "</s>" },                                   LLM_CHAT_TEMPLATE_FALCON_3      },
    { { "<|assistant|>", "<|user|>" },                                           LLM_CHAT_TEMPLATE_GLMEDGE       },
    { { "<|{{ item['role'] }}|>", "<|begin_of_image|>" },                        LLM_CHAT_TEMPLATE_GLMEDGE       },
    { { "<|user|>", "<|endoftext|>" },                                           LLM_CHAT_TEMPLATE_ZEPHYR        },
    { { "bos_token + message['role']" },                                         LLM_CHAT_TEMPLATE_MONARCH       },
    { { "<start_of_turn>" },                                                     LLM_CHAT_TEMPLATE_GEMMA         },
    { { "'\\n\\nAssistant: ' + eos_token" },                                     LLM_CHAT_TEMPLATE_ORION         },
    { { "GPT4 Correct " },                                                       LLM_CHAT_TEMPLATE_OPENCHAT      },
    { { "USER: ", "ASSISTANT: ", "SYSTEM: " },                                   LLM_CHAT_TEMPLATE_VICUNA_ORCA   },
    { { "USER: ", "ASSISTANT: " },                                               LLM_CHAT_TEMPLATE_VICUNA        },
    { { "### Instruction:", "<|EOT|>" },                                         LLM_CHAT_TEMPLATE_DEEPSEEK      },
    { { "<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>" },                           LLM_CHAT_TEMPLATE_COMMAND_R     },
    { { "<|start_header_id|>", "<|end_header_id|>" },                            LLM_CHAT_TEMPLATE_LLAMA_3       },
    { { "[gMASK]sop" },                                                          LLM_CHAT_TEMPLATE_CHATGLM_3     },
    { { LU8("<用户>") },                                                         LLM_CHAT_TEMPLATE_MINICPM       },
    { { "'Assistant: ' + message['content'] + eos_token" },                      LLM_CHAT_TEMPLATE_DEEPSEEK_2    },
    { { LU8("<｜Assistant｜>"), LU8("<｜User｜>"), LU8("<｜end▁of▁sentence｜>") }, LLM_CHAT_TEMPLATE_DEEPSEEK_3    },
    { { "[|system|]", "[|assistant|]", "[|endofturn|]", "[|tool|]" },            LLM_CHAT_TEMPLATE_EXAONE_4      },
    { { "[|system|]", "[|assistant|]", "[|endofturn|]" },                        LLM_CHAT_TEMPLATE_EXAONE_3      },
    { { "rwkv-world" },                                                          LLM_CHAT_TEMPLATE_RWKV_WORLD    },
    { { "{{- 'User: ' + message['content']|trim + '\\n\\n' -}}" },               LLM_CHAT_TEMPLATE_RWKV_WORLD    },
    { { "<|start_of_role|>", "<tool_call>", "g4_default_system_message" },       LLM_CHAT_TEMPLATE_GRANITE_4_0   },
    { { "<|start_of_role|>", "<tools>", "g4_default_system_message" },           LLM_CHAT_TEMPLATE_GRANITE_4_0   },
    { { "<|start_of_role|>", "<tool_call>" },                                    LLM_CHAT_TEMPLATE_GRANITE_4_1   },
    { { "<|start_of_role|>", "<tools>" },                                        LLM_CHAT_TEMPLATE_GRANITE_4_1   },
    { { "<|start_of_role|>" },                                                   LLM_CHAT_TEMPLATE_GRANITE_3_X   },
    { { "message['role'] + additional_special_tokens[0] + message['content'] + additional_special_tokens[1]" },
                                                                                 LLM_CHAT_TEMPLATE_GIGACHAT      },
    { { "<|role_start|>" },                                                      LLM_CHAT_TEMPLATE_MEGREZ        },
    { { LU8(" Ассистент:") },                                                    LLM_CHAT_TEMPLATE_YANDEX        },
    { { "<role>ASSISTANT</role>", "'HUMAN'" },                                   LLM_CHAT_TEMPLATE_BAILING       },
    { { "<role>ASSISTANT</role>", "\"HUMAN\"", "<think>" },                      LLM_CHAT_TEMPLATE_BAILING_THINK },
    { { "<role>ASSISTANT</role>", "<role>HUMAN</role>", "<|role_end|>" },        LLM_CHAT_TEMPLATE_BAILING2      },
    { { "<|header_start|>", "<|header_end|>" },                                  LLM_CHAT_TEMPLATE_LLAMA4        },
    { { "<|endofuserprompt|>" },                                                 LLM_CHAT_TEMPLATE_DOTS1         },
    { { "<|extra_0|>", "<|extra_4|>" },                                          LLM_CHAT_TEMPLATE_HUNYUAN_MOE   },
    { { "<|start|>", "<|channel|>" },                                            LLM_CHAT_TEMPLATE_OPENAI_MOE    },
    { { LU8("<｜hy_Assistant｜>"), LU8("<｜hy_begin▁of▁sentence｜>") },           LLM_CHAT_TEMPLATE_HUNYUAN_VL    },
    { { LU8("<｜hy_Assistant｜>"), LU8("<｜hy_place▁holder▁no▁3｜>") },           LLM_CHAT_TEMPLATE_HUNYUAN_DENSE },
    { { "<|im_assistant|>assistant<|im_middle|>" },                              LLM_CHAT_TEMPLATE_KIMI_K2       },
    { { "<seed:bos>" },                                                          LLM_CHAT_TEMPLATE_SEED_OSS      },
    { { "'Assistant: '  + message['content'] + '<|separator|>" },                LLM_CHAT_TEMPLATE_GROK_2        },
    { { LU8("[unused9]系统：[unused10]") },                                      LLM_CHAT_TEMPLATE_PANGU_EMBED   },
    { { "<|begin|>", "<|end|>", "<|content|>" },                                 LLM_CHAT_TEMPLATE_SOLAR_OPEN    },
};

llm_chat_template llm_chat_template_from_str(const std::string & name) {
    return k_templates_by_name.at(name);
}

llm_chat_template llm_chat_detect_template(const std::string & tmpl) {
    const auto named = k_templates_by_name.find(tmpl);
    if (named != k_templates_by_name.end()) {
        return named->second;
    }

    auto has = [&tmpl](const char * marker) {
        return tmpl.find(marker) != std::string::npos;
    };

    if (has("<|im_start|>")) {
        // SmolVLM only uses <|im_start|> as its BOS
        return has("<|im_sep|>")         ? LLM_CHAT_TEMPLATE_PHI_4
             : has("<end_of_utterance>") ? LLM_CHAT_TEMPLATE_SMOLVLM
             :                             LLM_CHAT_TEMPLATE_CHATML;
    }
    if (tmpl.compare(0, 7, "mistral") == 0 || has("[INST]")) {
        if (has("[SYSTEM_PROMPT]")) {
            return LLM_CHAT_TEMPLATE_MISTRAL_V7;
        }
        // the official v1 template, or the official v3 and v3-tekken ones
        if (has("' [INST] ' + system_message") || has("[AVAILABLE_TOOLS]")) {
            return has(" [INST]")     ? LLM_CHAT_TEMPLATE_MISTRAL_V1
                 : has("\"[INST]\"") ? LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN
                 :                     LLM_CHAT_TEMPLATE_MISTRAL_V3;
        }
        return has("content.strip()")     ? LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP
             : has("bos_token + '[INST]") ? LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS
             : has("<<SYS>>")             ? LLM_CHAT_TEMPLATE_LLAMA_2_SYS
             :                              LLM_CHAT_TEMPLATE_LLAMA_2;
    }
    for (const auto & entry : k_template_markers) {
        if (std::all_of(entry.markers.begin(), entry.markers.end(), has)) {
            return entry.tmpl;
        }
    }
    return LLM_CHAT_TEMPLATE_UNKNOWN;
}

static std::string trim(const std::string & str) {
    auto is_space = [](unsigned char c) { return isspace(c) != 0; };
    const auto first = std::find_if_not(str.begin(), str.end(), is_space);
    const auto last  = std::find_if_not(str.rbegin(), std::string::const_reverse_iterator(first), is_space).base();
    return std::string(first, last);
}

// every message as pre + role + mid + content + post
static void format_with_role(std::string & out, const chat_messages & chat,
        const char * pre, const char * mid, const char * post, bool trimmed = false) {
    for (const auto * msg : chat) {
        out.append(pre).append(msg->role).append(mid);
        out.append(trimmed ? trim(msg->content) : msg->content).append(post);
    }
}

namespace {
struct role_format {
    const char * role; // nullptr: every role without an entry before this one
    std::string  pre;
    std::string  post;
    bool         trimmed = false;
};
}

// every message as pre + content + post of its role; a role without an entry adds nothing
static void format_by_role(std::string & out, const chat_messages & chat, std::initializer_list<role_format> formats) {
    for (const auto * msg : chat) {
        const std::string_view role = msg->role;
        for (const auto & fmt : formats) {
            if (!fmt.role || role == fmt.role) {
                out.append(fmt.pre).append(fmt.trimmed ? trim(msg->content) : msg->content).append(fmt.post);
                break;
            }
        }
    }
}

static bool has_role(const llama_chat_message * msg, std::string_view role) {
    return role == msg->role;
}

static bool starts_with_system(const chat_messages & chat) {
    return !chat.empty() && has_role(chat[0], "system");
}

static std::string to_upper(std::string str) {
    std::transform(str.begin(), str.end(), str.begin(), ::toupper);
    return str;
}

int32_t llm_chat_apply_template(
    llm_chat_template tmpl,
    const std::vector<const llama_chat_message *> & chat,
    std::string & dest, bool add_ass) {
    std::string out;
    const char * ass = ""; // what add_ass appends to open the reply of the assistant

    switch (tmpl) {
        case LLM_CHAT_TEMPLATE_CHATML:
            format_with_role(out, chat, "<|im_start|>", "\n", "<|im_end|>\n");
            ass = "<|im_start|>assistant\n";
            break;
        case LLM_CHAT_TEMPLATE_MISTRAL_V7:
        case LLM_CHAT_TEMPLATE_MISTRAL_V7_TEKKEN: {
            const std::string space = tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V7 ? " " : "";
            format_by_role(out, chat, {
                { "system", "[SYSTEM_PROMPT]" + space, "[/SYSTEM_PROMPT]" },
                { "user",   "[INST]" + space,          "[/INST]"          },
                { nullptr,  space,                     "</s>"             },
            });
            break;
        }
        case LLM_CHAT_TEMPLATE_MISTRAL_V1:
        case LLM_CHAT_TEMPLATE_MISTRAL_V3:
        case LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN: {
            const char * lead  = tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V1 ? " " : "";
            const char * trail = tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V3_TEKKEN ? "" : " ";
            bool in_turn = false;
            for (const auto * msg : chat) {
                if (!in_turn) {
                    out.append(lead).append("[INST]").append(trail);
                    in_turn = true;
                }
                if (has_role(msg, "system")) {
                    out.append(msg->content).append("\n\n");
                } else if (has_role(msg, "user")) {
                    out.append(msg->content).append(lead).append("[/INST]");
                } else {
                    out.append(trail);
                    out.append(tmpl == LLM_CHAT_TEMPLATE_MISTRAL_V3 ? trim(msg->content) : msg->content).append("</s>");
                    in_turn = false;
                }
            }
            break;
        }
        case LLM_CHAT_TEMPLATE_LLAMA_2:
        case LLM_CHAT_TEMPLATE_LLAMA_2_SYS:
        case LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS:
        case LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP: {
            // the BOS of the first turn is left to the tokenizer
            out = "[INST] ";
            const char * open = "";
            for (const auto * msg : chat) {
                const std::string content = tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS_STRIP ? trim(msg->content) : msg->content;
                out.append(open);
                open = "";
                if (has_role(msg, "system")) {
                    // without <<SYS>> support the system message still opens the first turn
                    out += tmpl == LLM_CHAT_TEMPLATE_LLAMA_2 ? content + "\n" : "<<SYS>>\n" + content + "\n<</SYS>>\n\n";
                } else if (has_role(msg, "user")) {
                    out += content + " [/INST]";
                } else {
                    out += content + "</s>";
                    open = tmpl == LLM_CHAT_TEMPLATE_LLAMA_2_SYS_BOS ? "<s>[INST] " : "[INST] ";
                }
            }
            break;
        }
        case LLM_CHAT_TEMPLATE_PHI_3:
            format_with_role(out, chat, "<|", "|>\n", "<|end|>\n");
            ass = "<|assistant|>\n";
            break;
        case LLM_CHAT_TEMPLATE_PHI_4:
            format_with_role(out, chat, "<|im_start|>", "<|im_sep|>", "<|im_end|>");
            ass = "<|im_start|>assistant<|im_sep|>";
            break;
        case LLM_CHAT_TEMPLATE_FALCON_3:
            format_with_role(out, chat, "<|", "|>\n", "\n");
            ass = "<|assistant|>\n";
            break;
        case LLM_CHAT_TEMPLATE_ZEPHYR:
            format_with_role(out, chat, "<|", "|>\n", "<|endoftext|>\n");
            ass = "<|assistant|>\n";
            break;
        case LLM_CHAT_TEMPLATE_MONARCH:
            // the BOS of the first message is left to the tokenizer
            for (const auto * msg : chat) {
                out.append(msg == chat.front() ? "" : "<s>").append(msg->role).append("\n").append(msg->content).append("</s>\n");
            }
            ass = "<s>assistant\n";
            break;
        case LLM_CHAT_TEMPLATE_GEMMA: {
            // no system role: system messages are held back and open the next turn that is not the model's
            std::string system;
            for (const auto * msg : chat) {
                const std::string content = trim(msg->content);
                if (has_role(msg, "system")) {
                    system += content;
                    continue;
                }
                const bool model = has_role(msg, "assistant") || has_role(msg, "model");
                out.append("<start_of_turn>").append(model ? "model" : msg->role).append("\n");
                if (!model && !system.empty()) {
                    out += system + "\n\n";
                    system.clear();
                }
                out += content + "<end_of_turn>\n";
            }
            ass = "<start_of_turn>model\n";
            break;
        }
        case LLM_CHAT_TEMPLATE_ORION: {
            // no system role: system messages are held back and open the next user turn
            std::string system;
            for (const auto * msg : chat) {
                if (has_role(msg, "system")) {
                    system += msg->content;
                } else if (has_role(msg, "user")) {
                    out += "Human: " + (system.empty() ? "" : system + "\n\n") + msg->content + "\n\nAssistant: </s>";
                    system.clear();
                } else {
                    out.append(msg->content).append("</s>");
                }
            }
            break;
        }
        case LLM_CHAT_TEMPLATE_OPENCHAT:
            for (const auto * msg : chat) {
                std::string role = msg->role;
                if (role != "system") {
                    role[0] = toupper(role[0]);
                    out += "GPT4 Correct " + role + ": ";
                }
                out.append(msg->content).append("<|end_of_turn|>");
            }
            ass = "GPT4 Correct Assistant:";
            break;
        case LLM_CHAT_TEMPLATE_VICUNA:
        case LLM_CHAT_TEMPLATE_VICUNA_ORCA: {
            const bool orca = tmpl == LLM_CHAT_TEMPLATE_VICUNA_ORCA;
            format_by_role(out, chat, {
                { "system",    orca ? "SYSTEM: " : "", orca ? "\n" : "\n\n" },
                { "user",      "USER: ",               "\n"                 },
                { "assistant", "ASSISTANT: ",          "</s>\n"             },
            });
            ass = "ASSISTANT:";
            break;
        }
        case LLM_CHAT_TEMPLATE_DEEPSEEK:
            format_by_role(out, chat, {
                { "system",    "",                   ""              },
                { "user",      "### Instruction:\n", "\n"            },
                { "assistant", "### Response:\n",    "\n<|EOT|>\n"   },
            });
            ass = "### Response:\n";
            break;
        case LLM_CHAT_TEMPLATE_COMMAND_R:
            format_by_role(out, chat, {
                { "system",    "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|>",  "<|END_OF_TURN_TOKEN|>", true },
                { "user",      "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>",    "<|END_OF_TURN_TOKEN|>", true },
                { "assistant", "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>", "<|END_OF_TURN_TOKEN|>", true },
            });
            ass = "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>";
            break;
        case LLM_CHAT_TEMPLATE_LLAMA_3:
            format_with_role(out, chat, "<|start_header_id|>", "<|end_header_id|>\n\n", "<|eot_id|>", true);
            ass = "<|start_header_id|>assistant<|end_header_id|>\n\n";
            break;
        case LLM_CHAT_TEMPLATE_CHATGLM_3:
            out = "[gMASK]sop";
            format_with_role(out, chat, "<|", "|>\n ", "");
            ass = "<|assistant|>";
            break;
        case LLM_CHAT_TEMPLATE_CHATGLM_4:
            out = "[gMASK]<sop>";
            format_with_role(out, chat, "<|", "|>\n", "");
            ass = "<|assistant|>\n";
            break;
        case LLM_CHAT_TEMPLATE_GLMEDGE:
            format_with_role(out, chat, "<|", "|>\n", "");
            ass = "<|assistant|>";
            break;
        case LLM_CHAT_TEMPLATE_MINICPM:
            format_by_role(out, chat, {
                { "user",  LU8("<用户>"), "<AI>", true },
                { nullptr, "",            "",     true },
            });
            break;
        case LLM_CHAT_TEMPLATE_DEEPSEEK_2:
            format_by_role(out, chat, {
                { "system",    "",            "\n\n"                       },
                { "user",      "User: ",      "\n\n"                       },
                { "assistant", "Assistant: ", LU8("<｜end▁of▁sentence｜>") },
            });
            ass = "Assistant:";
            break;
        case LLM_CHAT_TEMPLATE_DEEPSEEK_3:
            format_by_role(out, chat, {
                { "system",    "",                    "\n\n"                       },
                { "user",      LU8("<｜User｜>"),      ""                           },
                { "assistant", LU8("<｜Assistant｜>"), LU8("<｜end▁of▁sentence｜>") },
            });
            ass = LU8("<｜Assistant｜>");
            break;
        case LLM_CHAT_TEMPLATE_DEEPSEEK_OCR:
            format_by_role(out, chat, { { nullptr, "", "" } });
            break;
        case LLM_CHAT_TEMPLATE_EXAONE_3:
        case LLM_CHAT_TEMPLATE_EXAONE_4:
            format_by_role(out, chat, {
                { "system",    "[|system|]",    "[|endofturn|]\n", true },
                { "user",      "[|user|]",      "\n",              true },
                { "assistant", "[|assistant|]", "[|endofturn|]\n", true },
                // EXAONE 3 has no tool role: its copy of this entry is never reached
                { tmpl == LLM_CHAT_TEMPLATE_EXAONE_4 ? "tool" : "assistant", "[|tool|]", "[|endofturn|]\n", true },
            });
            ass = "[|assistant|]";
            break;
        case LLM_CHAT_TEMPLATE_EXAONE_MOE:
            format_by_role(out, chat, {
                { "system",    "<|system|>\n",    "<|endofturn|>\n", true },
                { "user",      "<|user|>\n",      "<|endofturn|>\n", true },
                { "assistant", "<|assistant|>\n", "<|endofturn|>\n", true },
                { "tool",      "<|tool|>\n",      "<|endofturn|>\n", true },
            });
            ass = "<|assistant|>\n";
            break;
        case LLM_CHAT_TEMPLATE_RWKV_WORLD:
            // needs a model whose EOT token is "\n\n"
            format_by_role(out, chat, {
                { "system",    "System: ",    "\n\n", true },
                { "user",      "User: ",      "\n\n", true },
                { "assistant", "Assistant: ", "\n\n", true },
            });
            if (!chat.empty() && has_role(chat.back(), "user")) {
                out += "Assistant:";
            }
            break;
        case LLM_CHAT_TEMPLATE_GRANITE_3_X:
        case LLM_CHAT_TEMPLATE_GRANITE_4_0:
        case LLM_CHAT_TEMPLATE_GRANITE_4_1:
            for (const auto * msg : chat) {
                const bool tool_call = has_role(msg, "assistant_tool_call");
                out.append("<|start_of_role|>");
                out.append(tool_call && tmpl != LLM_CHAT_TEMPLATE_GRANITE_3_X ? "assistant" : msg->role);
                out.append("<|end_of_role|>").append(tool_call ? "<|tool_call|>" : "");
                out.append(msg->content).append("<|end_of_text|>\n");
            }
            ass = "<|start_of_role|>assistant<|end_of_role|>";
            break;
        case LLM_CHAT_TEMPLATE_GIGACHAT:
            // only a system message that opens the chat is used
            out = "<s>";
            if (starts_with_system(chat)) {
                out.append(chat[0]->content).append("<|message_sep|>");
            }
            format_by_role(out, chat, {
                { "user",      "user<|role_sep|>",      "<|message_sep|>available functions<|role_sep|>[]<|message_sep|>" },
                { "assistant", "assistant<|role_sep|>", "<|message_sep|>"                                                 },
            });
            ass = "assistant<|role_sep|>";
            break;
        case LLM_CHAT_TEMPLATE_MEGREZ:
            format_with_role(out, chat, "<|role_start|>", "<|role_end|>", "<|turn_end|>");
            ass = "<|role_start|>assistant<|role_end|>";
            break;
        case LLM_CHAT_TEMPLATE_YANDEX:
            // "\n\n" is the EOT token
            format_by_role(out, chat, {
                { "user",      LU8(" Пользователь: "), "\n\n" },
                { "assistant", LU8(" Ассистент: "),    "\n\n" },
            });
            ass = LU8(" Ассистент:[SEP]");
            break;
        case LLM_CHAT_TEMPLATE_BAILING:
        case LLM_CHAT_TEMPLATE_BAILING_THINK:
        case LLM_CHAT_TEMPLATE_BAILING2: {
            const bool v2 = tmpl == LLM_CHAT_TEMPLATE_BAILING2;
            if (v2 && !starts_with_system(chat)) {
                out = "<role>SYSTEM</role>detailed thinking off<|role_end|>";
            }
            for (const auto * msg : chat) {
                out += "<role>" + (has_role(msg, "user") ? "HUMAN" : to_upper(msg->role)) + "</role>";
                out.append(msg->content).append(v2 ? "<|role_end|>" : "");
            }
            ass = tmpl == LLM_CHAT_TEMPLATE_BAILING_THINK ? "<role>ASSISTANT</role><think>" : "<role>ASSISTANT</role>";
            break;
        }
        case LLM_CHAT_TEMPLATE_LLAMA4:
            format_with_role(out, chat, "<|header_start|>", "<|header_end|>\n\n", "<|eot|>", true);
            ass = "<|header_start|>assistant<|header_end|>\n\n";
            break;
        case LLM_CHAT_TEMPLATE_SMOLVLM:
            out = "<|im_start|>";
            format_by_role(out, chat, {
                { "system", "",            "\n\n"                },
                { "user",   "User: ",      "<end_of_utterance>\n" },
                { nullptr,  "Assistant: ", "<end_of_utterance>\n" },
            });
            ass = "Assistant:";
            break;
        case LLM_CHAT_TEMPLATE_DOTS1:
            format_by_role(out, chat, {
                { "system", "<|system|>",     "<|endofsystem|>"     },
                { "user",   "<|userprompt|>", "<|endofuserprompt|>" },
                { nullptr,  "<|response|>",   "<|endofresponse|>"   },
            });
            ass = "<|response|>";
            break;
        case LLM_CHAT_TEMPLATE_HUNYUAN_MOE:
            format_by_role(out, chat, {
                { "system",    "<|startoftext|>", "<|extra_4|>" },
                { "assistant", "",                "<|eos|>"     },
                { nullptr,     "<|startoftext|>", "<|extra_0|>" },
            });
            break;
        case LLM_CHAT_TEMPLATE_OPENAI_MOE:
            for (const auto * msg : chat) {
                out.append("<|start|>").append(msg->role).append("<|message|>").append(msg->content);
                out += has_role(msg, "assistant") ? "<|return|>" : "<|end|>";
            }
            ass = "<|start|>assistant";
            break;
        case LLM_CHAT_TEMPLATE_HUNYUAN_DENSE:
        case LLM_CHAT_TEMPLATE_HUNYUAN_VL: {
            // only a system message that opens the chat is used
            const bool vl = tmpl == LLM_CHAT_TEMPLATE_HUNYUAN_VL;
            out = vl ? LU8("<｜hy_begin▁of▁sentence｜>") : "";
            if (starts_with_system(chat)) {
                out.append(chat[0]->content).append(LU8("<｜hy_place▁holder▁no▁3｜>"));
            }
            if (vl) {
                format_by_role(out, chat, {
                    { "user",      "", LU8("<｜hy_User｜>")      },
                    { "assistant", "", LU8("<｜hy_Assistant｜>") },
                });
            } else {
                format_by_role(out, chat, {
                    { "assistant", LU8("<｜hy_Assistant｜>"), LU8("<｜hy_place▁holder▁no▁2｜>") },
                    { "user",      LU8("<｜hy_User｜>"),      LU8("<｜hy_Assistant｜>")          },
                });
            }
            break;
        }
        case LLM_CHAT_TEMPLATE_KIMI_K2:
            format_by_role(out, chat, {
                { "system",    "<|im_system|>system<|im_middle|>",       "<|im_end|>" },
                { "user",      "<|im_user|>user<|im_middle|>",           "<|im_end|>" },
                { "assistant", "<|im_assistant|>assistant<|im_middle|>", "<|im_end|>" },
                { "tool",      "<|im_system|>tool<|im_middle|>",         "<|im_end|>" },
                { nullptr,     "",                                       "<|im_end|>" },
            });
            ass = "<|im_assistant|>assistant<|im_middle|>";
            break;
        case LLM_CHAT_TEMPLATE_SEED_OSS:
            for (const auto * msg : chat) {
                out.append("<seed:bos>").append(msg->role).append("\n");
                out.append(has_role(msg, "assistant") ? trim(msg->content) : msg->content).append("<seed:eos>");
            }
            ass = "<seed:bos>assistant\n";
            break;
        case LLM_CHAT_TEMPLATE_GROK_2:
            format_by_role(out, chat, {
                { "system",    "System: ",    "<|separator|>\n\n", true  },
                { "user",      "Human: ",     "<|separator|>\n\n", true  },
                { "assistant", "Assistant: ", "<|separator|>\n\n", false },
            });
            ass = "Assistant:";
            break;
        case LLM_CHAT_TEMPLATE_PANGU_EMBED:
            if (!chat.empty() && !starts_with_system(chat)) {
                out = LU8("[unused9]系统：[unused10]");
            }
            format_by_role(out, chat, {
                { "system",    LU8("[unused9]系统："), "[unused10]" },
                { "user",      LU8("[unused9]用户："), "[unused10]" },
                { "assistant", LU8("[unused9]助手："), "[unused10]" },
                { "tool",      LU8("[unused9]工具："), "[unused10]" },
                { "function",  LU8("[unused9]方法："), "[unused10]" },
            });
            ass = LU8("[unused9]助手：");
            break;
        case LLM_CHAT_TEMPLATE_SOLAR_OPEN:
            format_with_role(out, chat, "<|begin|>", "<|content|>", "<|end|>");
            ass = "<|begin|>assistant";
            break;
        default:
            return -1;
    }

    if (add_ass) {
        out += ass;
    }
    dest = std::move(out);
    return dest.size();
}

int32_t llama_chat_builtin_templates(const char ** output, size_t len) {
    size_t i = 0;
    for (auto it = k_templates_by_name.begin(); it != k_templates_by_name.end() && i < len; ++it) {
        output[i++] = it->first.c_str();
    }
    return (int32_t) k_templates_by_name.size();
}
