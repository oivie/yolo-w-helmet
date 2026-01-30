# Contributing to YOLO Safety Helmet Detection

Thank you for your interest in contributing to this project! This document provides guidelines for contributing.

## 🤝 How to Contribute

### Reporting Bugs

1. **Check existing issues** first to avoid duplicates
2. **Create a detailed issue** with:
   - Clear description of the bug
   - Steps to reproduce
   - Expected vs actual behavior
   - System information (OS, Python version, GPU)
   - Error messages or logs

### Suggesting Features

1. **Open an issue** with the `enhancement` label
2. **Describe the feature** clearly:
   - What problem does it solve?
   - How should it work?
   - Any implementation ideas

### Contributing Code

#### Development Setup

1. **Fork the repository**
2. **Clone your fork:**
   ```bash
   git clone https://github.com/your-username/yolo-helmet-detection.git
   cd yolo-helmet-detection
   ```

3. **Create a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

4. **Install development dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

5. **Create a branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```

#### Code Style

- Follow **PEP 8** Python style guidelines
- Use **meaningful variable names**
- Add **docstrings** for functions and classes
- Keep functions **focused and small**
- Add **type hints** where appropriate

#### Testing

- Test your changes thoroughly
- Ensure existing functionality still works
- Add tests for new features when possible
- Test on different Python versions if available

#### Pull Request Process

1. **Update documentation** if needed
2. **Update README.md** with new features
3. **Ensure CI passes** (GitHub Actions)
4. **Create a clear PR description:**
   - What does this PR do?
   - Why is it needed?
   - How to test it?

## 📝 Development Guidelines

### Project Structure

```
├── helmet_detection_complete.py    # Main application
├── final_helmet_demo.py           # Demo version
├── scripts/                       # Specialized utilities
├── training/                      # Training scripts
├── models/                        # YOLO models
└── docs/                         # Documentation
```

### Model Development

- **Custom models** should go in `models/` directory
- **Training scripts** should go in `training/` directory
- **Document model performance** with metrics
- **Include training configuration** in comments

### Adding New Features

#### New Detection Scripts
1. Add script to appropriate directory (`scripts/` or root)
2. Follow existing naming convention
3. Include comprehensive argument parsing
4. Add performance metrics
5. Update README with usage example

#### Model Improvements
1. Document training process
2. Include performance comparisons
3. Provide model files or training instructions
4. Update model loading logic if needed

## 🐛 Bug Reports

### Include This Information:

**System Information:**
- OS (macOS, Windows, Linux)
- Python version
- PyTorch version
- GPU information (if applicable)

**Issue Details:**
- What you were trying to do
- What happened vs what you expected
- Complete error messages
- Screenshots if relevant

**Reproduction Steps:**
1. Step 1
2. Step 2
3. Step 3...

## 💡 Feature Requests

### Good Feature Requests Include:

- **Clear problem statement**
- **Proposed solution**
- **Use case examples**
- **Implementation suggestions** (optional)
- **Performance considerations**

### Examples of Great Contributions:

- **Performance improvements**
- **New detection capabilities**
- **Better visualization features**
- **Documentation improvements**
- **Cross-platform compatibility**
- **Model accuracy improvements**

## 🔄 Development Workflow

1. **Issue Discussion** - Discuss major changes first
2. **Fork & Branch** - Create feature branch from main
3. **Develop** - Write code following guidelines
4. **Test** - Ensure everything works
5. **Document** - Update docs if needed
6. **PR** - Submit pull request with clear description
7. **Review** - Address feedback if any
8. **Merge** - Maintainer merges when ready

## 📚 Resources

- **YOLO Documentation**: https://docs.ultralytics.com/
- **PyTorch Documentation**: https://pytorch.org/docs/
- **OpenCV Documentation**: https://docs.opencv.org/
- **Python Style Guide**: https://pep8.org/

## 🆘 Getting Help

- **GitHub Issues** - For bugs and features
- **GitHub Discussions** - For questions and ideas
- **Documentation** - Check README and docs first

## 📋 Code Review Checklist

Before submitting a PR, ensure:

- [ ] Code follows project style
- [ ] All tests pass
- [ ] Documentation is updated
- [ ] Performance is not degraded
- [ ] New features have examples
- [ ] Breaking changes are documented
- [ ] PR description is clear and complete

---

Thank you for contributing to YOLO Safety Helmet Detection! 🎯
