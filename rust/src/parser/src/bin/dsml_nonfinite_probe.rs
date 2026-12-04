// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Run from the repository root with:
// cargo run --manifest-path rust/Cargo.toml -p vllm-parser --bin dsml_nonfinite_probe
//
// This calls the normal V3.2, V4 and V4.1 DSML parsers with full inputs and incremental
// single-character chunks. Malformed numbers must survive as their original strings.
// Finite, typed controls must keep their JSON type.

use serde_json::{Value, json};
use vllm_parser::tool::{
    DeepSeekV4ToolParser, DeepSeekV32ToolParser, DeepSeekV41ToolParser, Tool, ToolParser,
    ToolParserOutput,
};

fn main() {
    let mut cases = 0;
    for family in ["v32", "v4", "v41"] {
        let (sep, outer) = match family {
            "v32" => ("", "function_calls"),
            "v4" => ("", "tool_calls"),
            _ => (" ", "calls"),
        };
        for (text, ty, nonfinite) in [
            ("NaN", "number", true),
            ("Infinity", "number", true),
            ("-Infinity", "number", true),
            ("1e999", "number", true),
            ("[1,1e999]", "array", true),
            (r#"{"n":1e999}"#, "object", true),
            ("12.5", "number", false),
            ("[1,2.5]", "array", false),
            (r#"{"n":2.5}"#, "object", false),
        ] {
            for typed in [true, false] {
                let schema = if typed {
                    json!({"type":"object","properties":{"x":{"type":ty}}})
                } else {
                    json!({"type":"object"})
                };
                let tool = Tool {
                    name: "probe".into(),
                    description: None,
                    strict: None,
                    defer_loading: None,
                    parameters: schema,
                };
                for attribute in ["", r#" string="false""#, r#" string="true""#] {
                    let tag = format!("｜DSML｜{sep}");
                    let input = format!(
                        "<{tag}{outer}>\n<{tag}invoke name=\"probe\">\n<{tag}parameter name=\"x\"{attribute}>{text}</{tag}parameter>\n</{tag}invoke>\n</{tag}{outer}>"
                    );
                    for split in [false, true] {
                        let mut parser = match family {
                            "v32" => DeepSeekV32ToolParser::create(std::slice::from_ref(&tool)),
                            "v4" => DeepSeekV4ToolParser::create(std::slice::from_ref(&tool)),
                            _ => DeepSeekV41ToolParser::create(std::slice::from_ref(&tool)),
                        }
                        .unwrap();
                        let mut output = ToolParserOutput::default();
                        if split {
                            for c in input.chars() {
                                parser
                                    .parse_into(c.encode_utf8(&mut [0u8; 4]), &mut output)
                                    .unwrap();
                            }
                        } else {
                            parser.parse_into(&input, &mut output).unwrap();
                        }
                        output.append(parser.finish().unwrap());
                        let calls = output.calls();
                        assert_eq!(calls.len(), 1, "{family} {input}");
                        let decoded: Value =
                            serde_json::from_str(&calls[0].arguments).expect("strict JSON");
                        let x = &decoded["x"];
                        if nonfinite || attribute.contains("true") {
                            assert_eq!(
                                x.as_str(),
                                Some(text),
                                "{family} {typed} {attribute} {split} {text} => {decoded}"
                            );
                        } else if typed {
                            assert_eq!(
                                x,
                                &serde_json::from_str::<Value>(text).unwrap(),
                                "{family} {text} => {decoded}"
                            );
                        }
                        cases += 1;
                    }
                }
            }
        }
    }
    println!("Passed {cases} cases across V3.2, V4 and V4.1.");
}
