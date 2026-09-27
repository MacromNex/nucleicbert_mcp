# NucleicBERT MCP Integration Test Prompts

This file contains structured test prompts for manual testing of the NucleicBERT MCP server integration.

## Tool Discovery Tests

### Test 1: List All Available Tools
**Prompt:**
"What tools are available from the NucleicBERT MCP server? Give me a brief description of each tool."

**Expected Result:** Should list all 13 tools with descriptions.

### Test 2: Get Tool Details
**Prompt:**
"Explain how to use the analyze_rna_sequence tool, including all available parameters."

**Expected Result:** Should provide detailed parameter information.

## Synchronous Tool Tests

### Test 3: RNA Sequence Validation
**Prompt:**
"Use the validate_rna_sequence tool to validate this RNA sequence: 'AUGCGCUAG'"

**Expected Result:** Should return validation results with composition analysis.

### Test 4: Invalid Sequence Test
**Prompt:**
"Validate this invalid RNA sequence: 'ATGXYZ123'"

**Expected Result:** Should return validation errors with clear messages.

### Test 5: List Available Configs
**Prompt:**
"Show me all available configuration files using the list_available_configs tool."

**Expected Result:** Should list config files with descriptions.

## Long-Running Job Tests (Submit API)

### Test 6: Submit Training Job
**Prompt:**
"Submit a pretraining job using submit_pretrain_model with input file 'examples/data/sample_sequences.txt', 2 epochs, and batch size 4."

**Expected Result:** Should return job_id and submission message.

### Test 7: Check Job Status
**Prompt:**
"Check the status of job [JOB_ID_FROM_TEST_6]"

**Expected Result:** Should return current job status and metadata.

### Test 8: View Job Logs
**Prompt:**
"Show me the last 20 lines of logs for job [JOB_ID_FROM_TEST_6]"

**Expected Result:** Should return recent log lines.

### Test 9: List All Jobs
**Prompt:**
"List all submitted jobs and their current status."

**Expected Result:** Should return list of all jobs.

### Test 10: Cancel Job (if still running)
**Prompt:**
"Cancel job [JOB_ID_FROM_TEST_6] if it's still running."

**Expected Result:** Should cancel job or report current status.

## File Path Resolution Tests

### Test 11: Relative Path Test
**Prompt:**
"Validate the RNA sequence in file 'examples/data/secondary_structure_sample.txt'"

**Expected Result:** Should resolve relative path and process file.

### Test 12: Absolute Path Test
**Prompt:**
"Validate the RNA sequence using absolute path: '/home/xux/Desktop/NucleicMCP/NucleicMCP/tool-mcps/nucleicbert_mcp/examples/data/sample_sequences.txt'"

**Expected Result:** Should process file with absolute path.

### Test 13: Non-existent File Test
**Prompt:**
"Try to validate RNA sequence from non-existent file: '/fake/path/file.txt'"

**Expected Result:** Should return clear error message about file not found.

## Batch Processing Tests

### Test 14: Submit Batch Analysis
**Prompt:**
"Submit a batch analysis job for these files: ['examples/data/sample_sequences.txt', 'examples/data/secondary_structure_sample.txt'] using a trained model."

**Expected Result:** Should submit batch job successfully.

### Test 15: Check Batch Results
**Prompt:**
"Get the results of batch job [BATCH_JOB_ID_FROM_TEST_14]"

**Expected Result:** Should return analysis results for all files.

## Real-World End-to-End Scenarios

### Test 16: Complete RNA Analysis Workflow
**Prompt:**
"I have an RNA sequence 'AUGCGCUAGCGCUAGCGCUAG'. First validate it, then if it's valid, analyze its composition and show me the results."

**Expected Result:** Should chain validation and analysis successfully.

### Test 17: Model Training Workflow
**Prompt:**
"I want to train a model using 'examples/data/sample_sequences.txt'. Submit the training job with 3 epochs, then monitor its progress until completion."

**Expected Result:** Should submit job and provide status monitoring guidance.

### Test 18: Conditional Processing
**Prompt:**
"Check if the file 'examples/data/sample_sequences.txt' exists and has valid RNA sequences. If so, submit it for training; otherwise, show me what's wrong."

**Expected Result:** Should validate input before processing.

## Error Handling Tests

### Test 19: Missing Required Parameter
**Prompt:**
"Use the validate_rna_sequence tool without providing any sequence."

**Expected Result:** Should return clear parameter error.

### Test 20: Invalid Model File
**Prompt:**
"Try to analyze RNA sequence 'AUGCGCUAG' using a non-existent model file '/fake/model.pt'"

**Expected Result:** Should return file not found error.

### Test 21: Invalid Job ID
**Prompt:**
"Check the status of job 'invalid_job_id_123'"

**Expected Result:** Should return job not found error.

## Performance Tests

### Test 22: Large Sequence Validation
**Prompt:**
"Validate this long RNA sequence: [GENERATE_LONG_SEQUENCE_500_NUCLEOTIDES]"

**Expected Result:** Should handle large input efficiently.

### Test 23: Multiple Tool Calls
**Prompt:**
"List available configs, validate sequence 'AUGCGC', and list all current jobs."

**Expected Result:** Should handle multiple tool calls correctly.

## Integration-Specific Tests

### Test 24: Tool Output Format
**Prompt:**
"Use validate_rna_sequence on 'AUGCGC' and show me the exact JSON structure returned."

**Expected Result:** Should return properly formatted JSON output.

### Test 25: Context Preservation
**Prompt:**
"Submit a job and then immediately check its status. The job ID should be remembered from the previous response."

**Expected Result:** Should maintain context between tool calls.

---

## Test Results Template

For each test, record:
- ✅/❌ **Status**: Pass/Fail
- **Response Time**: How long the tool took
- **Output**: Brief description of actual output
- **Issues**: Any problems found
- **Notes**: Additional observations

## Summary Checklist

After running all tests, verify:
- [ ] All sync tools execute successfully
- [ ] Submit API workflow works end-to-end
- [ ] Job management tools function correctly
- [ ] Error handling provides clear messages
- [ ] File path resolution works for relative and absolute paths
- [ ] Batch processing handles multiple inputs
- [ ] Performance is acceptable for expected use cases
- [ ] Integration maintains tool context and state